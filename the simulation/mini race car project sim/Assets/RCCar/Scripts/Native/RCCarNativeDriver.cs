using System;
using Unity.Collections;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.Rendering;

namespace RCCar.Native
{
    public enum DriverControlMode
    {
        NativeCSharp = 0,
        PythonVideoBridge = 1
    }

    /// <summary>
    /// Hybrid Unity RC car driver supporting two live modes (toggleable with 'M' or HUD):
    /// 1. PythonVideoBridge (default): streams FPVCamera over HTTP MJPEG (127.0.0.1:23459) to
    ///    Python modular_driver / smart_driver and applies incoming 16-byte UDP drive packets
    ///    (127.0.0.1:23458) to RCCarPhysicsController, matching the physical WiFi RC car architecture.
    /// 2. NativeCSharp: captures FPVCamera directly via RenderTexture + AsyncGPUReadback, runs
    ///    MatColorScanner / AdaptiveDashFinder / NativeLapController in C#, and drives physics.
    /// </summary>
    public class RCCarNativeDriver : MonoBehaviour
    {
        [Header("References")]
        public Camera fpvCamera;
        public RCCarPhysicsController physicsController;
        public FpvCameraMjpegStreamer mjpegStreamer;
        public RCCarUdpReceiver udpReceiver;

        [Header("Control Mode")]
        public DriverControlMode controlMode = DriverControlMode.PythonVideoBridge;

        [Header("Capture Settings")]
        public int captureWidth = 640;
        public int captureHeight = 360;
        public int workWidth = NativeDriverConfig.WorkWidth; // 424
        public bool useAsyncReadback = true;
        public bool flipVerticalInput = true; // Unity readback row 0 is bottom -> flip to top-down OpenCV layout
        public bool renderOverlay = true;
        public float speedPerTick = 0.145f;   // (0.09 < x < 0.2) m/s per throttle tick

        [Header("Scanner Settings")]
        public int scanConfirmFrames = NativeDriverConfig.AutoScanConfirmFrames;
        public int scanWindow = NativeDriverConfig.AutoScanWindow;
        public bool autoArmAfterLock = false;

        public MatColorScanner Scanner { get; private set; }
        public AdaptiveDashFinder Finder { get; private set; }
        public NativeLapController Controller { get; private set; }

        public PerceptionResult LastPerception { get; private set; }
        public DriverCommand LastCommand { get; private set; }
        public string StatusText { get; private set; } = "Initializing scanner...";
        public bool IsLocked => Scanner != null && Scanner.Locked;
        public bool IsArmed => Controller != null && Controller.Armed;
        public bool IsPythonBridgeMode => controlMode == DriverControlMode.PythonVideoBridge;
        public bool UdpLinkActive => udpReceiver != null && udpReceiver.HasActiveLink;
        public long UdpPacketCount => udpReceiver != null ? udpReceiver.PacketCount : 0L;
        public int StreamClientCount => mjpegStreamer != null ? mjpegStreamer.ConnectedClients : 0;
        public string StreamUrl => mjpegStreamer != null ? mjpegStreamer.StreamUrl : "http://127.0.0.1:23459/stream.mjpg";
        public float StreamFps => mjpegStreamer != null ? mjpegStreamer.ActualStreamFps : 0f;
        public int ScanProgress { get; private set; }
        public int ScanTotal { get; private set; } = NativeDriverConfig.AutoScanConfirmFrames;
        public double VisionProcMs { get; private set; }
        public float VisionFps { get; private set; }
        public Texture2D OverlayTexture => _overlayTex;
        public int WorkFullWidth => _downW;
        public int WorkFullHeight => _downH;
        public int CropTopPx => _cropTopPx;

        private RenderTexture _renderRt;
        private RenderTexture _downRt;
        private Texture2D _readbackTex;
        private Texture2D _overlayTex;
        private Color32[] _overlayPixels;
        private int _downW;
        private int _downH;
        private int _cropTopPx;
        private int _workH;

        private byte[] _fullTopDownRgb;
        private byte[] _workRgb;
        private bool _hasNewFrame;
        private int _pendingReadbacks;
        private readonly object _frameLock = new object();
        private byte[] _readbackStaging;
        private int _readbackW;
        private int _readbackH;

        private int _fpsFrames;
        private float _fpsTimer;

        private void Awake()
        {
            Application.runInBackground = true;
            if (fpvCamera == null) fpvCamera = GetComponentInChildren<Camera>(true);
            if (physicsController == null) physicsController = GetComponent<RCCarPhysicsController>();
            if (mjpegStreamer == null) mjpegStreamer = GetComponent<FpvCameraMjpegStreamer>();
            if (udpReceiver == null) udpReceiver = GetComponent<RCCarUdpReceiver>();

            Scanner = new MatColorScanner(scanConfirmFrames, scanWindow);
            Finder = new AdaptiveDashFinder();
            Controller = new NativeLapController();
            ScanTotal = scanConfirmFrames;

            if (controlMode == DriverControlMode.PythonVideoBridge)
            {
                StatusText = $"Python Video Bridge: waiting for UDP packets | {StreamUrl}";
                LastCommand = new DriverCommand(
                    NativeDriverConfig.Center,
                    NativeDriverConfig.ThrottleStop,
                    0f,
                    "BRIDGE_WAIT",
                    StatusText);
            }
            else
            {
                LastCommand = new DriverCommand(
                    NativeDriverConfig.Center,
                    NativeDriverConfig.ThrottleStop,
                    0f,
                    "SCANNING",
                    "align car with dashes");
            }

            if (physicsController != null)
                physicsController.OnReset += HandleCarReset;

            AllocateBuffers();
        }

        private void OnDestroy()
        {
            if (physicsController != null)
                physicsController.OnReset -= HandleCarReset;

            if (SystemInfo.supportsAsyncGPUReadback)
            {
                try { AsyncGPUReadback.WaitAllRequests(); } catch { /* ignore */ }
            }
            ReleaseBuffers();
        }

        private void AllocateBuffers()
        {
            ReleaseBuffers();

            int capW = Mathf.Max(160, captureWidth);
            int capH = Mathf.Max(90, captureHeight);
            _downW = Mathf.Max(160, workWidth);
            _downH = Mathf.Max(90, Mathf.RoundToInt(capH * (_downW / (float)capW)));

            float cropFrac = GroundCameraModel.CropTopFraction(_downW, _downH);
            _cropTopPx = Mathf.Clamp(Mathf.RoundToInt(_downH * cropFrac), 0, _downH - 16);
            _workH = _downH - _cropTopPx;

            _renderRt = new RenderTexture(capW, capH, 24, RenderTextureFormat.ARGB32)
            {
                name = "NativeDriverCaptureRT",
                filterMode = FilterMode.Bilinear,
                antiAliasing = 1
            };
            _renderRt.Create();

            _downRt = new RenderTexture(_downW, _downH, 0, RenderTextureFormat.ARGB32)
            {
                name = "NativeDriverDownRT",
                filterMode = FilterMode.Bilinear,
                antiAliasing = 1
            };
            _downRt.Create();

            _readbackTex = new Texture2D(_downW, _downH, TextureFormat.RGB24, mipChain: false)
            {
                name = "NativeDriverReadbackTex"
            };

            _overlayTex = new Texture2D(_downW, _downH, TextureFormat.RGBA32, mipChain: false)
            {
                name = "NativeDriverOverlayTex",
                filterMode = FilterMode.Bilinear
            };
            _overlayPixels = new Color32[_downW * _downH];

            _fullTopDownRgb = new byte[_downW * _downH * 3];
            _workRgb = new byte[_downW * _workH * 3];
            _readbackStaging = new byte[_downW * _downH * 3];
        }

        private void ReleaseBuffers()
        {
            if (_renderRt != null) { _renderRt.Release(); Destroy(_renderRt); _renderRt = null; }
            if (_downRt != null) { _downRt.Release(); Destroy(_downRt); _downRt = null; }
            if (_readbackTex != null) { Destroy(_readbackTex); _readbackTex = null; }
            if (_overlayTex != null) { Destroy(_overlayTex); _overlayTex = null; }
        }

        public void ToggleArm()
        {
            if (!IsLocked)
            {
                StatusText = "Still scanning road colors...";
                return;
            }
            if (Controller.Armed)
            {
                Controller.Disarm();
                physicsController?.ClearAutonomousCommand();
            }
            else
            {
                Controller.Arm(Time.timeAsDouble);
            }
        }

        public void Arm()
        {
            if (IsLocked && !Controller.Armed)
                Controller.Arm(Time.timeAsDouble);
        }

        public void Disarm()
        {
            Controller.Disarm();
            physicsController?.ClearAutonomousCommand();
        }

        public void RescanColors()
        {
            Controller.Disarm();
            physicsController?.ClearAutonomousCommand();
            Scanner.Reset();
            Finder.ClearProfile();
            LastPerception = null;
            ScanProgress = 0;
            StatusText = "Re-scanning road colors...";
            LastCommand = new DriverCommand(NativeDriverConfig.Center, NativeDriverConfig.ThrottleStop, 0f, "SCANNING", "align car with dashes");
        }

        public void ToggleAutoSpeed()
        {
            Controller.AutoSpeed = !Controller.AutoSpeed;
        }

        public void ToggleFlexDashes()
        {
            bool next = !Finder.FlexDashes;
            Finder.FlexDashes = next;
            Scanner.SetFlexDashes(next);
        }

        public void CycleLineMode()
        {
            Finder.LineMode = (LineMode)(((int)Finder.LineMode + 1) % 3);
        }

        public void ToggleControlMode()
        {
            controlMode = controlMode == DriverControlMode.PythonVideoBridge
                ? DriverControlMode.NativeCSharp
                : DriverControlMode.PythonVideoBridge;

            physicsController?.ClearAutonomousCommand();

            if (controlMode == DriverControlMode.PythonVideoBridge)
            {
                Controller?.Disarm();
                if (mjpegStreamer != null && !mjpegStreamer.IsStreaming)
                    mjpegStreamer.StartStreaming();
                if (udpReceiver != null)
                    udpReceiver.StartListening();

                StatusText = $"Python Video Bridge: waiting for UDP packets | {StreamUrl}";
                LastCommand = new DriverCommand(
                    NativeDriverConfig.Center,
                    NativeDriverConfig.ThrottleStop,
                    0f,
                    "BRIDGE_WAIT",
                    StatusText);
            }
            else
            {
                StatusText = IsLocked ? "Native C# ready (press A to arm)" : "Scanning road colors...";
                LastCommand = new DriverCommand(
                    NativeDriverConfig.Center,
                    NativeDriverConfig.ThrottleStop,
                    0f,
                    IsLocked ? "DISARMED" : "SCANNING",
                    StatusText);
            }
        }

        private void HandleCarReset()
        {
            if (controlMode == DriverControlMode.NativeCSharp && Controller != null && Controller.Armed)
                Controller.Arm(Time.timeAsDouble);
            else
                physicsController?.ClearAutonomousCommand();
        }

        private void Update()
        {
            Keyboard kb = Keyboard.current;
            if (kb != null)
            {
                if (kb.mKey.wasPressedThisFrame)
                    ToggleControlMode();

                if (controlMode == DriverControlMode.NativeCSharp)
                {
                    if (kb.aKey.wasPressedThisFrame && !kb.wKey.isPressed && !kb.sKey.isPressed)
                        ToggleArm();
                    if (kb.dKey.wasPressedThisFrame && !Controller.Armed && !kb.wKey.isPressed && !kb.sKey.isPressed)
                        RescanColors();
                    if (kb.uKey.wasPressedThisFrame)
                        ToggleAutoSpeed();
                    if (kb.fKey.wasPressedThisFrame)
                        ToggleFlexDashes();
                }
            }

            if (controlMode == DriverControlMode.PythonVideoBridge)
            {
                UpdatePythonBridge();
                return;
            }

            // Process any freshly completed GPU readback
            bool gotFrame = false;
            lock (_frameLock)
            {
                if (_hasNewFrame && _readbackW == _downW && _readbackH == _downH)
                {
                    CopyToTopDownAndCrop(_readbackStaging, _downW, _downH);
                    _hasNewFrame = false;
                    gotFrame = true;
                }
            }

            if (gotFrame)
                ProcessFrame(Time.timeAsDouble);

            _fpsTimer += Time.unscaledDeltaTime;
            if (_fpsTimer >= 1f)
            {
                VisionFps = _fpsFrames / _fpsTimer;
                _fpsFrames = 0;
                _fpsTimer = 0f;
            }
        }

        private void UpdatePythonBridge()
        {
            if (udpReceiver == null)
            {
                physicsController?.ClearAutonomousCommand();
                StatusText = "Python Video Bridge: RCCarUdpReceiver component missing";
                LastCommand = new DriverCommand(
                    NativeDriverConfig.Center,
                    NativeDriverConfig.ThrottleStop,
                    0f,
                    "BRIDGE_WAIT",
                    StatusText);
                return;
            }

            udpReceiver.GetSnapshot(out int steerByte, out int thrByte, out bool active, out long pkts);
            if (active)
            {
                float steerNorm = Mathf.Clamp((steerByte - NativeDriverConfig.Center) / 96f, -1f, 1f);
                float rawSpeed = (thrByte - NativeDriverConfig.ThrottleStop) * speedPerTick;
                float targetSpeed = physicsController != null
                    ? Mathf.Clamp(rawSpeed, -physicsController.maxReverseSpeed, physicsController.maxForwardSpeed)
                    : rawSpeed;

                physicsController?.SetAutonomousCommand(steerNorm, targetSpeed);

                bool moving = Mathf.Abs(thrByte - NativeDriverConfig.ThrottleStop) > 0;
                string state = moving ? "TRACK" : "BRIDGE_IDLE";
                StatusText = $"UDP steer={steerByte} thr={thrByte} ({pkts} pkts) | MJPEG {StreamClientCount} client(s) @ {StreamFps:0.0} fps";
                LastCommand = new DriverCommand(steerByte, thrByte, steerNorm, state, StatusText);
            }
            else
            {
                physicsController?.ClearAutonomousCommand();
                StatusText = pkts > 0
                    ? $"UDP timeout ({pkts} pkts rx) | MJPEG {StreamClientCount} client(s) -> {StreamUrl}"
                    : $"Waiting for Python driver on UDP {udpReceiver.listenPort} | {StreamUrl}";
                LastCommand = new DriverCommand(
                    NativeDriverConfig.Center,
                    NativeDriverConfig.ThrottleStop,
                    0f,
                    "BRIDGE_WAIT",
                    StatusText);
            }
        }

        private void LateUpdate()
        {
            if (controlMode == DriverControlMode.PythonVideoBridge)
                return;

            if (fpvCamera == null || _renderRt == null || _downRt == null)
                return;

            bool canAsync = useAsyncReadback && SystemInfo.supportsAsyncGPUReadback;
            if (canAsync && _pendingReadbacks >= 1)
                return;

            RenderTexture prevTarget = fpvCamera.targetTexture;
            try
            {
                fpvCamera.targetTexture = _renderRt;
                fpvCamera.Render();
            }
            finally
            {
                fpvCamera.targetTexture = prevTarget;
            }

            Graphics.Blit(_renderRt, _downRt);

            if (canAsync)
            {
                _pendingReadbacks++;
                AsyncGPUReadback.Request(_downRt, 0, TextureFormat.RGB24, OnReadback);
            }
            else if (_readbackTex != null)
            {
                RenderTexture prevActive = RenderTexture.active;
                try
                {
                    RenderTexture.active = _downRt;
                    _readbackTex.ReadPixels(new Rect(0, 0, _downW, _downH), 0, 0, false);
                    _readbackTex.Apply(false, false);
                }
                finally
                {
                    RenderTexture.active = prevActive;
                }

                NativeArray<byte> raw = _readbackTex.GetRawTextureData<byte>();
                lock (_frameLock)
                {
                    if (_readbackStaging.Length == raw.Length)
                    {
                        raw.CopyTo(_readbackStaging);
                        _readbackW = _downW;
                        _readbackH = _downH;
                        _hasNewFrame = true;
                    }
                }
            }
        }

        private void OnReadback(AsyncGPUReadbackRequest req)
        {
            _pendingReadbacks = Mathf.Max(0, _pendingReadbacks - 1);
            if (req.hasError)
                return;

            NativeArray<byte> data = req.GetData<byte>();
            if (!data.IsCreated || data.Length == 0)
                return;

            lock (_frameLock)
            {
                if (_readbackStaging == null || _readbackStaging.Length != data.Length)
                    return;
                data.CopyTo(_readbackStaging);
                _readbackW = req.width;
                _readbackH = req.height;
                _hasNewFrame = true;
            }
        }

        private void CopyToTopDownAndCrop(byte[] src, int w, int h)
        {
            int rowBytes = w * 3;
            for (int dstY = 0; dstY < h; dstY++)
            {
                int srcY = flipVerticalInput ? (h - 1 - dstY) : dstY;
                Buffer.BlockCopy(src, srcY * rowBytes, _fullTopDownRgb, dstY * rowBytes, rowBytes);
            }
            Buffer.BlockCopy(_fullTopDownRgb, _cropTopPx * rowBytes, _workRgb, 0, _workH * rowBytes);
        }

        private void ProcessFrame(double now)
        {
            _fpsFrames++;

            if (!Scanner.Locked)
            {
                ScanResult sr = Scanner.Step(_workRgb, _downW, _workH, _downH, _cropTopPx, wantMask: false);
                LastPerception = sr.PreviewPerc;
                ScanProgress = sr.Progress;
                ScanTotal = sr.Total;
                StatusText = sr.StatusText;
                VisionProcMs = sr.PreviewPerc != null ? sr.PreviewPerc.ProcMs : 0.0;

                if (sr.LockedProfile != null)
                {
                    Finder.SetProfile(sr.LockedProfile, allowDrift: true);
                    Finder.SetHorizon(sr.BestHorizon);
                    if (autoArmAfterLock)
                        Controller.Arm(now);
                }

                LastCommand = new DriverCommand(
                    NativeDriverConfig.Center,
                    NativeDriverConfig.ThrottleStop,
                    0f,
                    sr.LockedProfile != null ? (Controller.Armed ? "TRACK" : "DISARMED") : "SCANNING",
                    sr.StatusText);

                if (!Controller.Armed)
                    physicsController?.ClearAutonomousCommand();
            }
            else
            {
                Finder.TurnHint = Controller.TurnHint(now);
                PerceptionResult perc = Finder.Find(_workRgb, _downW, _workH, _downH, _cropTopPx, wantMask: false);
                LastPerception = perc;
                VisionProcMs = perc.ProcMs;

                DriverCommand cmd = Controller.Update(perc, now);
                LastCommand = cmd;
                StatusText = cmd.Detail;

                if (physicsController != null)
                {
                    if (Controller.Armed)
                    {
                        float targetSpeed = cmd.ThrottleDelta * speedPerTick;
                        targetSpeed = Mathf.Clamp(targetSpeed, -physicsController.maxReverseSpeed, physicsController.maxForwardSpeed);
                        physicsController.SetAutonomousCommand(cmd.SteerNorm, targetSpeed);
                    }
                    else
                    {
                        physicsController.ClearAutonomousCommand();
                    }
                }
            }

            if (renderOverlay && _overlayTex != null)
                UpdateOverlayTexture(LastPerception);
        }

        private void UpdateOverlayTexture(PerceptionResult perc)
        {
            int w = _downW;
            int h = _downH;

            // Fill upright bottom-to-top Color32 buffer from top-down _fullTopDownRgb
            for (int topY = 0; topY < h; topY++)
            {
                int texY = h - 1 - topY;
                int srcRow = topY * w * 3;
                int dstRow = texY * w;
                for (int x = 0; x < w; x++)
                {
                    int si = srcRow + x * 3;
                    _overlayPixels[dstRow + x] = new Color32(_fullTopDownRgb[si], _fullTopDownRgb[si + 1], _fullTopDownRgb[si + 2], 255);
                }
            }

            // Dim crop band separator
            DrawHLine(0, w - 1, _cropTopPx, new Color32(120, 120, 140, 255));

            if (perc != null && perc.Cam != null)
            {
                // Horizon line in full image coordinates
                int hY = Mathf.RoundToInt(perc.Cam.Yh + _cropTopPx);
                DrawHLine(0, w - 1, hY, new Color32(0, 210, 255, 255));

                // Candidate dash boxes (amber)
                var chainSet = new System.Collections.Generic.HashSet<int>();
                for (int i = 0; i < perc.Chain.Count; i++)
                    chainSet.Add(perc.Chain[i].Id);

                Color32 candCol = new Color32(255, 165, 30, 255);
                for (int i = 0; i < perc.Dashes.Count; i++)
                {
                    Dash d = perc.Dashes[i];
                    if (chainSet.Contains(d.Id)) continue;
                    DrawRect(d.bx, d.by + _cropTopPx, d.bx + d.w, d.by + d.h + _cropTopPx, candCol);
                }

                // Selected chain boxes (bright green) and connecting polyline
                Color32 chainCol = new Color32(50, 245, 95, 255);
                for (int i = 0; i < perc.Chain.Count; i++)
                {
                    Dash d = perc.Chain[i];
                    DrawRect(d.bx, d.by + _cropTopPx, d.bx + d.w, d.by + d.h + _cropTopPx, chainCol);
                    if (i > 0)
                    {
                        Dash prev = perc.Chain[i - 1];
                        DrawLine(
                            Mathf.RoundToInt(prev.x), Mathf.RoundToInt(prev.y) + _cropTopPx,
                            Mathf.RoundToInt(d.x), Mathf.RoundToInt(d.y) + _cropTopPx,
                            chainCol);
                    }
                }

                // Pure-pursuit lookahead target dot
                if (perc.HasTarget)
                {
                    perc.Cam.ToImage(perc.Target.x, perc.Target.y, out float tx, out float ty);
                    Color32 tgtCol = (Controller != null && Controller.Tight)
                        ? new Color32(255, 65, 65, 255)
                        : new Color32(255, 240, 40, 255);
                    DrawFilledCircle(Mathf.RoundToInt(tx), Mathf.RoundToInt(ty) + _cropTopPx, 5, tgtCol);
                }
            }

            _overlayTex.SetPixels32(_overlayPixels);
            _overlayTex.Apply(false, false);
        }

        private void SetPixelTopDown(int x, int topY, Color32 c)
        {
            if (x < 0 || x >= _downW || topY < 0 || topY >= _downH) return;
            _overlayPixels[(_downH - 1 - topY) * _downW + x] = c;
        }

        private void DrawHLine(int x0, int x1, int topY, Color32 c)
        {
            if (topY < 0 || topY >= _downH) return;
            int a = Mathf.Max(0, x0);
            int b = Mathf.Min(_downW - 1, x1);
            int row = (_downH - 1 - topY) * _downW;
            for (int x = a; x <= b; x++)
                _overlayPixels[row + x] = c;
        }

        private void DrawRect(int x0, int y0, int x1, int y1, Color32 c)
        {
            for (int x = x0; x <= x1; x++)
            {
                SetPixelTopDown(x, y0, c);
                SetPixelTopDown(x, y1, c);
            }
            for (int y = y0; y <= y1; y++)
            {
                SetPixelTopDown(x0, y, c);
                SetPixelTopDown(x1, y, c);
            }
        }

        private void DrawLine(int x0, int y0, int x1, int y1, Color32 c)
        {
            int dx = Mathf.Abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
            int dy = -Mathf.Abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
            int err = dx + dy;
            int guard = _downW + _downH + 16;
            while (guard-- > 0)
            {
                SetPixelTopDown(x0, y0, c);
                if (x0 == x1 && y0 == y1) break;
                int e2 = 2 * err;
                if (e2 >= dy) { err += dy; x0 += sx; }
                if (e2 <= dx) { err += dx; y0 += sy; }
            }
        }

        private void DrawFilledCircle(int cx, int cy, int r, Color32 c)
        {
            int r2 = r * r;
            for (int dy = -r; dy <= r; dy++)
            {
                for (int dx = -r; dx <= r; dx++)
                {
                    if (dx * dx + dy * dy <= r2)
                        SetPixelTopDown(cx + dx, cy + dy, c);
                }
            }
        }
    }
}
