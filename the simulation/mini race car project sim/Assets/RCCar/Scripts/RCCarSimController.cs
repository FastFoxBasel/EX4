using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using UnityEngine;
using UnityEngine.InputSystem;
using Debug = UnityEngine.Debug;

/// <summary>
/// Drives BlackBroncoRC using Ackermann bicycle physics tuned to the physical RC car's
/// UDP steering/throttle protocol (Assets/DrivepythoonCode/modular_driver/).
/// Uses the New Input System (Keyboard.current) and keeps running in background so the
/// Python OpenCV driver window stays responsive while driving.
/// </summary>
public class RCCarSimController : MonoBehaviour
{
    [Header("References")]
    public RCCarUdpReceiver udpReceiver;
    public FpvCameraMjpegStreamer streamer;
    public Camera fpvCamera;
    public Camera overviewCamera;
    public Transform wheelFL;
    public Transform wheelFR;
    public Transform wheelRL;
    public Transform wheelRR;

    [Header("Physical Protocol (beginner_car_control.py)")]
    public int steeringCenterByte = 112;   // 0x70 trimmed center
    public int steeringLockTicks = 96;     // full lock ticks from center
    public int throttleStopByte = 128;     // 0x80 motor off
    public int throttleDeadband = 4;

    [Header("Motion Physics (matched to map_memory.py)")]
    public float speedPerTick = 0.09f;     // m/s per throttle tick above/below stop
    public float maxForwardSpeed = 3.5f;   // m/s
    public float maxReverseSpeed = 2.0f;   // m/s
    public float accelRate = 5.5f;         // m/s^2
    public float brakeDecelRate = 9.0f;    // m/s^2
    public float coastDecelRate = 4.5f;    // m/s^2
    public float maxSteerAngleDeg = 28f;   // physical front-wheel lock
    public float steerServoSpeedDegPerSec = 220f;
    public float wheelRadius = 0.110f;     // 0.145 m * 0.76 scale
    public float fallbackWheelbase = 0.578f;
    public float manualDriveSpeed = 2.6f;

    [Header("Python Driver Launcher")]
    public string pythonExecutable = "python";
    public string launcherRelativePath = "DrivepythoonCode/run_unity_sim.py";
    public bool hidePythonConsole = true;
    public bool showHud = true;

    private float _wheelbase;
    private float _currentSpeed;
    private float _currentSteerDeg;
    private float _wheelSpinDeg;
    private Vector3 _spawnPos;
    private Quaternion _spawnRot;
    private bool _showingOverview;

    private Process _pythonProcess;
    private string _activePythonMode = "";
    private readonly object _pythonLogLock = new object();
    private string _lastPythonLine = "";
    private bool _manualInputActive;
    private Collider[] _ownColliders;

    private GUIStyle _panelStyle;
    private GUIStyle _labelStyle;
    private GUIStyle _headerStyle;

    private void Awake()
    {
        // Crucial: keep Unity rendering, streaming MJPEG, and moving when Python window has focus!
        Application.runInBackground = true;

        AutoFindReferences();

        _ownColliders = GetComponentsInChildren<Collider>(true);
        _spawnPos = transform.position;
        _spawnRot = transform.rotation;

        if (wheelFL != null && wheelRL != null)
        {
            float dist = Vector3.Distance(
                new Vector3(wheelFL.position.x, 0f, wheelFL.position.z),
                new Vector3(wheelRL.position.x, 0f, wheelRL.position.z));
            _wheelbase = dist > 0.1f ? dist : fallbackWheelbase;
        }
        else
        {
            _wheelbase = fallbackWheelbase;
        }

        ApplyCameraView(showOverview: false);
    }

    private void AutoFindReferences()
    {
        if (udpReceiver == null)
            udpReceiver = GetComponent<RCCarUdpReceiver>();
        if (streamer == null)
            streamer = GetComponent<FpvCameraMjpegStreamer>();
        if (fpvCamera == null)
            fpvCamera = GetComponentInChildren<Camera>(true);

        if (wheelFL == null) wheelFL = transform.Find("Wheels/Wheel_FL");
        if (wheelFR == null) wheelFR = transform.Find("Wheels/Wheel_FR");
        if (wheelRL == null) wheelRL = transform.Find("Wheels/Wheel_RL");
        if (wheelRR == null) wheelRR = transform.Find("Wheels/Wheel_RR");

        if (overviewCamera == null)
        {
            Camera[] allCams = Resources.FindObjectsOfTypeAll<Camera>();
            for (int i = 0; i < allCams.Length; i++)
            {
                Camera cam = allCams[i];
                if (cam != null && cam != fpvCamera && cam.gameObject.scene.IsValid() && cam.gameObject.name == "Main Camera")
                {
                    overviewCamera = cam;
                    break;
                }
            }
        }
    }

    private void Update()
    {
        Keyboard kb = Keyboard.current;
        if (kb != null)
        {
            if (kb.rKey.wasPressedThisFrame)
                ResetToSpawn();
            if (kb.tabKey.wasPressedThisFrame)
                ToggleCamera();
        }
    }

    private void FixedUpdate()
    {
        float dt = Time.fixedDeltaTime;

        float targetSteerNorm = 0f;
        float targetSpeed = 0f;
        bool manualActive = false;

        Keyboard kb = Keyboard.current;
        if (kb != null)
        {
            bool fwd = kb.wKey.isPressed || kb.upArrowKey.isPressed;
            bool back = kb.sKey.isPressed || kb.downArrowKey.isPressed;
            bool left = kb.aKey.isPressed || kb.leftArrowKey.isPressed;
            bool right = kb.dKey.isPressed || kb.rightArrowKey.isPressed;

            if (fwd || back || left || right)
            {
                manualActive = true;
                if (fwd && !back) targetSpeed = manualDriveSpeed;
                else if (back && !fwd) targetSpeed = -manualDriveSpeed * 0.7f;
                if (right && !left) targetSteerNorm = 1f;
                else if (left && !right) targetSteerNorm = -1f;
            }
        }

        if (!manualActive && udpReceiver != null)
        {
            udpReceiver.GetSnapshot(out int steerByte, out int thrByte, out bool linkActive, out _);
            if (linkActive)
            {
                float lockDenom = Mathf.Max(1f, steeringLockTicks);
                targetSteerNorm = Mathf.Clamp((steerByte - steeringCenterByte) / lockDenom, -1f, 1f);
                int thrDelta = thrByte - throttleStopByte;
                targetSpeed = Mathf.Abs(thrDelta) < throttleDeadband
                    ? 0f
                    : Mathf.Clamp(thrDelta * speedPerTick, -maxReverseSpeed, maxForwardSpeed);
            }
        }
        _manualInputActive = manualActive;

        // Smooth front-wheel steering servo
        float targetSteerDeg = targetSteerNorm * maxSteerAngleDeg;
        _currentSteerDeg = Mathf.MoveTowards(_currentSteerDeg, targetSteerDeg, steerServoSpeedDegPerSec * dt);

        // Smooth acceleration / braking / coasting
        float rate;
        if (Mathf.Abs(targetSpeed) < 0.01f)
            rate = coastDecelRate;
        else if (Mathf.Sign(targetSpeed) != Mathf.Sign(_currentSpeed) && Mathf.Abs(_currentSpeed) > 0.05f)
            rate = brakeDecelRate;
        else
            rate = accelRate;
        _currentSpeed = Mathf.MoveTowards(_currentSpeed, targetSpeed, rate * dt);

        // Ackermann bicycle kinematics (reversing naturally inverts yaw rate for 3-point backups)
        if (Mathf.Abs(_currentSpeed) > 0.001f)
        {
            float yawRateRad = (_currentSpeed / Mathf.Max(0.2f, _wheelbase)) * Mathf.Tan(_currentSteerDeg * Mathf.Deg2Rad);
            float deltaYawDeg = yawRateRad * Mathf.Rad2Deg * dt;
            transform.rotation = transform.rotation * Quaternion.Euler(0f, deltaYawDeg, 0f);
            Vector3 nextPos = transform.position + transform.forward * (_currentSpeed * dt);
            nextPos.x = Mathf.Clamp(nextPos.x, -28f, 28f);
            nextPos.z = Mathf.Clamp(nextPos.z, -28f, 28f);
            nextPos.y = SampleGroundHeight(nextPos);
            transform.position = nextPos;
        }

        // Spin & steer all 4 wheels around their exact local axle pivots
        _wheelSpinDeg = (_wheelSpinDeg + (_currentSpeed / Mathf.Max(0.05f, wheelRadius)) * Mathf.Rad2Deg * dt) % 360f;
        if (wheelFR != null) wheelFR.localRotation = Quaternion.Euler(_wheelSpinDeg, _currentSteerDeg, 0f);
        if (wheelFL != null) wheelFL.localRotation = Quaternion.Euler(-_wheelSpinDeg, 180f + _currentSteerDeg, 0f);
        if (wheelRR != null) wheelRR.localRotation = Quaternion.Euler(_wheelSpinDeg, 0f, 0f);
        if (wheelRL != null) wheelRL.localRotation = Quaternion.Euler(-_wheelSpinDeg, 180f, 0f);
    }

    private float SampleGroundHeight(Vector3 pos)
    {
        Vector3 origin = new Vector3(pos.x, pos.y + 0.6f, pos.z);
        RaycastHit[] hits = Physics.RaycastAll(origin, Vector3.down, 2.0f, ~0, QueryTriggerInteraction.Ignore);
        float bestY = float.NegativeInfinity;
        for (int i = 0; i < hits.Length; i++)
        {
            Collider col = hits[i].collider;
            if (col == null || IsOwnCollider(col))
                continue;
            if (hits[i].point.y > bestY)
                bestY = hits[i].point.y;
        }
        return bestY > float.NegativeInfinity ? bestY : 0.0f;
    }

    private bool IsOwnCollider(Collider col)
    {
        if (_ownColliders == null) return false;
        for (int i = 0; i < _ownColliders.Length; i++)
        {
            if (_ownColliders[i] == col)
                return true;
        }
        return false;
    }

    public void ResetToSpawn()
    {
        transform.position = _spawnPos;
        transform.rotation = _spawnRot;
        _currentSpeed = 0f;
        _currentSteerDeg = 0f;
        _wheelSpinDeg = 0f;
    }

    public void ToggleCamera()
    {
        if (overviewCamera == null)
            return;
        ApplyCameraView(!_showingOverview);
    }

    private void ApplyCameraView(bool showOverview)
    {
        if (overviewCamera == null)
        {
            _showingOverview = false;
            if (fpvCamera != null)
            {
                fpvCamera.gameObject.SetActive(true);
                fpvCamera.enabled = true;
            }
            return;
        }

        _showingOverview = showOverview;
        if (showOverview)
        {
            overviewCamera.gameObject.SetActive(true);
            overviewCamera.enabled = true;
            if (fpvCamera != null)
                fpvCamera.depth = 0;
            overviewCamera.depth = 1;
        }
        else
        {
            if (fpvCamera != null)
            {
                fpvCamera.gameObject.SetActive(true);
                fpvCamera.enabled = true;
                fpvCamera.depth = 1;
            }
            overviewCamera.depth = 0;
        }
    }

    private string GetDriverBaseRoot()
    {
#if UNITY_EDITOR
        return Application.dataPath;
#else
        return Application.streamingAssetsPath;
#endif
    }

    private string ResolvePythonExecutable(string driverRoot)
    {
        if (!string.IsNullOrEmpty(pythonExecutable) &&
            Path.IsPathRooted(pythonExecutable) &&
            File.Exists(pythonExecutable))
        {
            return pythonExecutable;
        }

        string bundledPython = Path.Combine(driverRoot, "python", "python.exe");
        if (File.Exists(bundledPython))
            return bundledPython;

        string pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (!string.IsNullOrEmpty(pathEnv))
        {
            string[] candidates = { "python.exe", "py.exe" };
            string[] dirs = pathEnv.Split(Path.PathSeparator);
            for (int c = 0; c < candidates.Length; c++)
            {
                for (int i = 0; i < dirs.Length; i++)
                {
                    string dir = dirs[i]?.Trim();
                    if (string.IsNullOrEmpty(dir))
                        continue;
                    if (dir.IndexOf("\\WindowsApps", StringComparison.OrdinalIgnoreCase) >= 0)
                        continue;
                    try
                    {
                        string full = Path.Combine(dir, candidates[c]);
                        if (File.Exists(full))
                            return full;
                    }
                    catch
                    {
                        // Ignore malformed PATH entries
                    }
                }
            }
        }

        return string.IsNullOrEmpty(pythonExecutable) ? "python" : pythonExecutable;
    }

    public void LaunchPythonDriver(string mode)
    {
        StopPythonDriver();

        string baseRoot = GetDriverBaseRoot();
        string scriptPath = Path.Combine(baseRoot, launcherRelativePath);
        string driverRoot = Path.GetDirectoryName(scriptPath);
        if (!File.Exists(scriptPath))
        {
            Debug.LogError(
                $"[RCCarSimController] Python launcher not found: {scriptPath}. " +
                "In standalone builds, verify PythonDriverBuildCopier copied DrivepythoonCode into StreamingAssets/DrivepythoonCode.");
            return;
        }

        string resolvedPython = ResolvePythonExecutable(driverRoot);
        int udpPort = udpReceiver != null ? udpReceiver.listenPort : 23458;
        string streamUrl = streamer != null ? streamer.StreamUrl : "http://127.0.0.1:23459/stream.mjpg";

#if UNITY_EDITOR
        string workingDir = driverRoot;
#else
        string workingDir = Path.Combine(Application.persistentDataPath, "PythonDriver");
        try { Directory.CreateDirectory(workingDir); } catch { workingDir = driverRoot; }
#endif

        string baseArgs = $"\"{scriptPath}\" --mode {mode} --udp-port {udpPort} --stream-url {streamUrl}";

        try
        {
            ProcessStartInfo psi;
            if (hidePythonConsole)
            {
                psi = new ProcessStartInfo
                {
                    FileName = resolvedPython,
                    Arguments = $"-u {baseArgs}",
                    WorkingDirectory = workingDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    StandardOutputEncoding = Encoding.UTF8,
                    StandardErrorEncoding = Encoding.UTF8
                };
                psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
            }
            else
            {
                psi = new ProcessStartInfo
                {
                    FileName = resolvedPython,
                    Arguments = baseArgs,
                    WorkingDirectory = workingDir,
                    UseShellExecute = true,
                    CreateNoWindow = false
                };
            }

            lock (_pythonLogLock)
            {
                _lastPythonLine = "Starting Python driver...";
            }

            Process proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
            if (hidePythonConsole)
            {
                proc.OutputDataReceived += (sender, e) =>
                {
                    if (!string.IsNullOrEmpty(e.Data))
                    {
                        SetLastPythonLine(e.Data);
                        Debug.Log($"[Python] {e.Data}");
                    }
                };
                proc.ErrorDataReceived += (sender, e) =>
                {
                    if (!string.IsNullOrEmpty(e.Data))
                    {
                        SetLastPythonLine(e.Data);
                        Debug.LogWarning($"[Python] {e.Data}");
                    }
                };
            }
            proc.Exited += (sender, e) =>
            {
                try
                {
                    int code = proc.ExitCode;
                    SetLastPythonLine($"Exited (code {code})");
                    Debug.Log($"[Python] Process exited with code {code}.");
                }
                catch
                {
                    // Process may already be disposed during shutdown
                }
            };

            if (!proc.Start())
            {
                proc.Dispose();
                Debug.LogError($"[RCCarSimController] Failed to start Python driver process: {resolvedPython}");
                return;
            }

            if (hidePythonConsole)
            {
                proc.BeginOutputReadLine();
                proc.BeginErrorReadLine();
            }

            _pythonProcess = proc;
            _activePythonMode = mode;
            Debug.Log($"[RCCarSimController] Launched Python driver ({mode}) using '{resolvedPython}' (hiddenConsole={hidePythonConsole}): {psi.Arguments}");
        }
        catch (Exception ex)
        {
            Debug.LogError($"[RCCarSimController] Failed to launch Python driver ('{resolvedPython}'): {ex.Message}");
        }
    }

    private void SetLastPythonLine(string line)
    {
        string trimmed = line.Trim();
        if (trimmed.Length > 70)
            trimmed = trimmed.Substring(0, 67) + "...";
        lock (_pythonLogLock)
        {
            _lastPythonLine = trimmed;
        }
    }

    public void StopPythonDriver()
    {
        try
        {
            if (_pythonProcess != null)
            {
                if (!_pythonProcess.HasExited)
                    _pythonProcess.Kill();
                _pythonProcess.Dispose();
            }
        }
        catch
        {
            // Ignore cleanup errors if process already exited
        }
        _pythonProcess = null;
        _activePythonMode = "";
        lock (_pythonLogLock)
        {
            _lastPythonLine = "";
        }
    }

    private void OnDestroy()
    {
        StopPythonDriver();
    }

    private void OnApplicationQuit()
    {
        StopPythonDriver();
    }

    private void InitGuiStyles()
    {
        if (_panelStyle != null)
            return;
        Texture2D bgTex = new Texture2D(1, 1);
        bgTex.SetPixel(0, 0, new Color(0.06f, 0.07f, 0.09f, 0.84f));
        bgTex.Apply();

        _panelStyle = new GUIStyle(GUI.skin.box)
        {
            normal = { background = bgTex },
            padding = new RectOffset(10, 10, 8, 8)
        };
        _headerStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = 13,
            fontStyle = FontStyle.Bold,
            normal = { textColor = Color.white }
        };
        _labelStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = 12,
            normal = { textColor = new Color(0.88f, 0.90f, 0.94f) }
        };
    }

    private void OnGUI()
    {
        if (!showHud)
            return;
        InitGuiStyles();

        int steerByte = steeringCenterByte;
        int thrByte = throttleStopByte;
        bool linkActive = false;
        long pktCount = 0;
        if (udpReceiver != null)
            udpReceiver.GetSnapshot(out steerByte, out thrByte, out linkActive, out pktCount);

        float streamFps = streamer != null ? streamer.ActualStreamFps : 0f;
        string streamRes = streamer != null ? streamer.Resolution : "-";
        int clients = streamer != null ? streamer.ConnectedClients : 0;
        string pyLine;
        lock (_pythonLogLock)
        {
            pyLine = _lastPythonLine;
        }

        GUILayout.BeginArea(new Rect(12, 12, 360, 248), _panelStyle);
        GUILayout.Label("RC Car Simulation Bridge", _headerStyle);

        string statusText;
        Color statusColor;
        if (_manualInputActive)
        {
            statusColor = new Color(0.42f, 0.95f, 0.50f);
            statusText = "MANUAL DRIVE (WASD / Arrows)";
        }
        else if (linkActive && Mathf.Abs(thrByte - throttleStopByte) >= throttleDeadband)
        {
            statusColor = new Color(0.42f, 0.95f, 0.50f);
            statusText = $"PYTHON DRIVING  (pkts: {pktCount})";
        }
        else if (linkActive)
        {
            statusColor = new Color(0.75f, 0.95f, 0.45f);
            statusText = $"PYTHON IDLE (pkts: {pktCount}) - Press A in Python";
        }
        else
        {
            statusColor = new Color(0.98f, 0.78f, 0.35f);
            statusText = "WAITING FOR PYTHON";
        }

        GUI.color = statusColor;
        GUILayout.Label(statusText, _labelStyle);
        GUI.color = Color.white;

        GUILayout.Label($"Steer: {steerByte} (center {steeringCenterByte})   Angle: {_currentSteerDeg:+0.0;-0.0;0.0} deg", _labelStyle);
        GUILayout.Label($"Throttle: {thrByte} (stop {throttleStopByte})   Speed: {_currentSpeed:0.00} m/s", _labelStyle);
        GUILayout.Label($"FPV Stream: {streamRes}  {streamFps:0.0} fps   Clients: {clients}", _labelStyle);
        if (!string.IsNullOrEmpty(_activePythonMode))
            GUILayout.Label($"Active Python: {_activePythonMode}", _labelStyle);
        if (!string.IsNullOrEmpty(pyLine))
            GUILayout.Label($"Py: {pyLine}", _labelStyle);

        GUILayout.Space(4);
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("Run White")) LaunchPythonDriver("white");
        if (GUILayout.Button("Run Auto")) LaunchPythonDriver("auto");
        if (GUILayout.Button("Run Smart")) LaunchPythonDriver("smart");
        GUILayout.EndHorizontal();

        GUILayout.BeginHorizontal();
        if (GUILayout.Button("Stop Python")) StopPythonDriver();
        if (GUILayout.Button("Toggle Cam (Tab)")) ToggleCamera();
        if (GUILayout.Button("Reset (R)")) ResetToSpawn();
        GUILayout.EndHorizontal();

        GUILayout.Label("Unity focus: WASD/Arrows, Tab=cam, R=reset | Python: A=arm", _labelStyle);
        GUILayout.EndArea();
    }
}
