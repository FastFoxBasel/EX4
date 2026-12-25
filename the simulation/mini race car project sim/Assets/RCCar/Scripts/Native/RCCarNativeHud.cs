using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;

namespace RCCar.Native
{
    /// <summary>
    /// Self-contained in-Unity OnGUI dashboard for the native C# RC car simulation:
    /// - Full-screen crisp FPV vision overlay in the Game View (horizon, dash boxes,
    ///   chain polyline, lookahead target, bottom vision status bar)
    /// - Small top-right Vision PIP when switched to Overview Camera (Tab)
    /// - Enlarged Speedometer, Steering Gauge &amp; 4-Wheel Physics Telemetry cluster
    /// - Enlarged collapsible top-left control &amp; tuning panel (H or [-]/[+])
    /// - Start/Finish lap timer
    /// </summary>
    public class RCCarNativeHud : MonoBehaviour
    {
        public RCCarNativeDriver driver;
        public RCCarPhysicsController physicsController;
        public bool showHud = true;
        public bool showFullScreenVisionOverlay = true;
        public bool showVisionPip = true;
        public bool showWheelTelemetry = true;
        public bool controlsExpanded = true;

        private GUIStyle _panelStyle;
        private GUIStyle _headerStyle;
        private GUIStyle _labelStyle;
        private GUIStyle _smallStyle;
        private GUIStyle _badgeStyle;
        private GUIStyle _speedBigStyle;
        private GUIStyle _buttonStyle;
        private GUIStyle _bottomBarStyle;
        private Texture2D _panelBgTex;
        private Texture2D _cardBgTex;
        private Texture2D _whiteTex;
        private Texture2D _barBgTex;
        private Texture2D _circleTex;
        private Texture2D _bottomBarBgTex;

        // Reusable set for candidate vs chain separation
        private readonly HashSet<int> _chainIds = new HashSet<int>();

        // Lap timer
        private Transform _startFinishTf;
        private bool _hasStartFinish;
        private Vector3 _startFinishPos;
        private Vector3 _startFinishFwd;
        private float _prevSignedDist;
        private int _lapCount;
        private float _currentLapStart;
        private bool _lapTimerRunning;
        private float _lastLapTime;
        private float _bestLapTime = float.PositiveInfinity;

        private void Awake()
        {
            if (driver == null) driver = GetComponent<RCCarNativeDriver>();
            if (physicsController == null) physicsController = GetComponent<RCCarPhysicsController>();
            if (physicsController != null)
                physicsController.OnReset += ResetLapTimer;
        }

        private void Start()
        {
            InitStartFinish();
        }

        private void OnDestroy()
        {
            if (physicsController != null)
                physicsController.OnReset -= ResetLapTimer;
            if (_panelBgTex != null) Destroy(_panelBgTex);
            if (_cardBgTex != null) Destroy(_cardBgTex);
            if (_whiteTex != null) Destroy(_whiteTex);
            if (_barBgTex != null) Destroy(_barBgTex);
            if (_circleTex != null) Destroy(_circleTex);
            if (_bottomBarBgTex != null) Destroy(_bottomBarBgTex);
        }

        private void InitStartFinish()
        {
            GameObject sf = GameObject.Find("StartFinishLine");
            if (sf != null)
            {
                _startFinishTf = sf.transform;
                _startFinishPos = sf.transform.position;
                _startFinishFwd = sf.transform.forward;
                _hasStartFinish = true;
                _prevSignedDist = Vector3.Dot(transform.position - _startFinishPos, _startFinishFwd);
            }
        }

        private void ResetLapTimer()
        {
            _lapCount = 0;
            _lapTimerRunning = false;
            _lastLapTime = 0f;
            _currentLapStart = Time.time;
            if (_hasStartFinish)
                _prevSignedDist = Vector3.Dot(transform.position - _startFinishPos, _startFinishFwd);
        }

        public static void QuitApplication()
        {
#if UNITY_EDITOR
            UnityEditor.EditorApplication.isPlaying = false;
#else
            Application.Quit();
#endif
        }

        private void Update()
        {
            Keyboard kb = Keyboard.current;
            if (kb != null)
            {
                if (kb.hKey.wasPressedThisFrame)
                    controlsExpanded = !controlsExpanded;
                if (kb.escapeKey.wasPressedThisFrame)
                    QuitApplication();
            }

            // Lap crossing detection (StartFinishLine plane)
            if (_hasStartFinish && _startFinishTf != null)
            {
                Vector3 rel = transform.position - _startFinishPos;
                float signedDist = Vector3.Dot(rel, _startFinishFwd);
                float lateral = Mathf.Abs(Vector3.Dot(rel, _startFinishTf.right));
                if (lateral < 3.0f && _prevSignedDist < 0f && signedDist >= 0f)
                {
                    float now = Time.time;
                    if (_lapTimerRunning && (now - _currentLapStart) > 4.0f)
                    {
                        _lastLapTime = now - _currentLapStart;
                        _lapCount++;
                        if (_lastLapTime < _bestLapTime) _bestLapTime = _lastLapTime;
                        _currentLapStart = now;
                    }
                    else if (!_lapTimerRunning)
                    {
                        _lapTimerRunning = true;
                        _currentLapStart = now;
                    }
                }
                _prevSignedDist = signedDist;
            }
        }

        private static Texture2D MakeSolidTex(Color c)
        {
            var t = new Texture2D(1, 1, TextureFormat.RGBA32, false);
            t.SetPixel(0, 0, c);
            t.Apply();
            return t;
        }

        private static Texture2D MakeCircleTex(int size)
        {
            var t = new Texture2D(size, size, TextureFormat.RGBA32, false)
            {
                filterMode = FilterMode.Bilinear
            };
            float half = (size - 1) * 0.5f;
            float outerR = half - 0.5f;
            float innerR = half - 2.6f;
            var px = new Color32[size * size];
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float d = Mathf.Sqrt((x - half) * (x - half) + (y - half) * (y - half));
                    if (d <= innerR)
                        px[y * size + x] = new Color32(255, 255, 255, 255); // tinted at draw time
                    else if (d <= outerR)
                        px[y * size + x] = new Color32(20, 20, 20, 230);    // dark border
                    else
                        px[y * size + x] = new Color32(0, 0, 0, 0);
                }
            }
            t.SetPixels32(px);
            t.Apply();
            return t;
        }

        private void InitStyles()
        {
            if (_panelStyle != null) return;

            _panelBgTex = MakeSolidTex(new Color(0.05f, 0.06f, 0.09f, 0.84f));
            _cardBgTex = MakeSolidTex(new Color(0.10f, 0.12f, 0.17f, 0.92f));
            _whiteTex = MakeSolidTex(Color.white);
            _barBgTex = MakeSolidTex(new Color(0.16f, 0.19f, 0.25f, 0.94f));
            _bottomBarBgTex = MakeSolidTex(new Color(0.07f, 0.09f, 0.13f, 0.92f));
            _circleTex = MakeCircleTex(32);

            _panelStyle = new GUIStyle(GUI.skin.box)
            {
                normal = { background = _panelBgTex },
                padding = new RectOffset(12, 12, 10, 10)
            };
            _headerStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 15,
                fontStyle = FontStyle.Bold,
                normal = { textColor = Color.white }
            };
            _labelStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 13,
                normal = { textColor = new Color(0.90f, 0.92f, 0.96f) }
            };
            _smallStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 12,
                normal = { textColor = new Color(0.84f, 0.88f, 0.93f) }
            };
            _badgeStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 16,
                fontStyle = FontStyle.Bold,
                normal = { textColor = Color.white }
            };
            _speedBigStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 32,
                fontStyle = FontStyle.Bold,
                normal = { textColor = Color.white }
            };
            _buttonStyle = new GUIStyle(GUI.skin.button)
            {
                fontSize = 13,
                fontStyle = FontStyle.Bold
            };
            _bottomBarStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 15,
                fontStyle = FontStyle.Bold,
                alignment = TextAnchor.MiddleLeft,
                normal = { textColor = new Color(0.95f, 0.96f, 0.98f) }
            };
        }

        private static Color StateColor(string state)
        {
            switch (state)
            {
                case "TRACK": return new Color(0.32f, 0.96f, 0.48f);
                case "RECOVER":
                case "SEEK": return new Color(1.0f, 0.72f, 0.25f);
                case "COAST":
                case "SEARCH": return new Color(1.0f, 0.36f, 0.32f);
                case "BACKUP": return new Color(0.95f, 0.45f, 0.98f);
                case "MANUAL": return new Color(0.45f, 0.85f, 1.0f);
                case "SCANNING": return new Color(0.98f, 0.82f, 0.35f);
                case "BRIDGE_IDLE": return new Color(0.40f, 0.86f, 1.0f);
                case "BRIDGE_WAIT": return new Color(0.98f, 0.80f, 0.32f);
                default: return new Color(0.78f, 0.82f, 0.88f);
            }
        }

        private void DrawRectFilled(Rect r, Color c)
        {
            Color prev = GUI.color;
            GUI.color = c;
            GUI.DrawTexture(r, _whiteTex);
            GUI.color = prev;
        }

        private void DrawRectOutline(float x, float y, float w, float h, float thickness, Color c)
        {
            Color prev = GUI.color;
            GUI.color = c;
            GUI.DrawTexture(new Rect(x, y, w, thickness), _whiteTex);
            GUI.DrawTexture(new Rect(x, y + h - thickness, w, thickness), _whiteTex);
            GUI.DrawTexture(new Rect(x, y, thickness, h), _whiteTex);
            GUI.DrawTexture(new Rect(x + w - thickness, y, thickness, h), _whiteTex);
            GUI.color = prev;
        }

        private void DrawScreenLine(Vector2 a, Vector2 b, float width, Color c)
        {
            float dx = b.x - a.x;
            float dy = b.y - a.y;
            float len = Mathf.Sqrt(dx * dx + dy * dy);
            if (len < 0.5f) return;

            float angle = Mathf.Atan2(dy, dx) * Mathf.Rad2Deg;
            Matrix4x4 prevMatrix = GUI.matrix;
            Color prevColor = GUI.color;

            GUIUtility.RotateAroundPivot(angle, a);
            GUI.color = c;
            GUI.DrawTexture(new Rect(a.x, a.y - width * 0.5f, len, width), _whiteTex);

            GUI.matrix = prevMatrix;
            GUI.color = prevColor;
        }

        private void DrawFullScreenVisionOverlay(PerceptionResult perc, string badgeState, string profileLbl)
        {
            int fullW = driver.WorkFullWidth;
            int fullH = driver.WorkFullHeight;
            int cropTop = driver.CropTopPx;

            if (fullW > 0 && fullH > 0)
            {
                // Fixed vertical FOV -> scale uniformly by height and center X so overlays match any Game View ratio
                float scale = Screen.height / (float)fullH;
                float cxOffset = Screen.width * 0.5f - (fullW * 0.5f) * scale;

                // Subtle crop-band divider
                float cropSy = cropTop * scale;
                DrawRectFilled(new Rect(0f, cropSy, Screen.width, 1f), new Color(0.55f, 0.58f, 0.65f, 0.35f));

                if (perc != null && perc.Cam != null)
                {
                    // Full-width cyan horizon line
                    float horizonSy = (perc.Cam.Yh + cropTop) * scale;
                    DrawRectFilled(new Rect(0f, horizonSy - 1f, Screen.width, 2f), new Color(0.15f, 0.88f, 1.0f, 0.90f));

                    // Build chain ID set
                    _chainIds.Clear();
                    for (int i = 0; i < perc.Chain.Count; i++)
                        _chainIds.Add(perc.Chain[i].Id);

                    // Non-chain candidate dashes (amber)
                    Color candColor = new Color(1.0f, 0.65f, 0.12f, 0.90f);
                    for (int i = 0; i < perc.Dashes.Count; i++)
                    {
                        Dash d = perc.Dashes[i];
                        if (_chainIds.Contains(d.Id)) continue;
                        DrawRectOutline(
                            cxOffset + d.bx * scale,
                            (d.by + cropTop) * scale,
                            d.w * scale,
                            d.h * scale,
                            2f,
                            candColor);
                    }

                    // Selected chain dashes + connecting polyline (bright green)
                    Color chainColor = new Color(0.22f, 0.98f, 0.40f, 0.95f);
                    for (int i = 0; i < perc.Chain.Count; i++)
                    {
                        Dash d = perc.Chain[i];
                        DrawRectOutline(
                            cxOffset + d.bx * scale,
                            (d.by + cropTop) * scale,
                            d.w * scale,
                            d.h * scale,
                            2.5f,
                            chainColor);

                        if (i > 0)
                        {
                            Dash prev = perc.Chain[i - 1];
                            Vector2 pa = new Vector2(cxOffset + prev.x * scale, (prev.y + cropTop) * scale);
                            Vector2 pb = new Vector2(cxOffset + d.x * scale, (d.y + cropTop) * scale);
                            DrawScreenLine(pa, pb, 3f, chainColor);
                        }
                    }

                    // Pure-pursuit lookahead target dot (yellow, or red when tight)
                    if (perc.HasTarget)
                    {
                        perc.Cam.ToImage(perc.Target.x, perc.Target.y, out float tx, out float ty);
                        float sx = cxOffset + tx * scale;
                        float sy = (ty + cropTop) * scale;
                        float dotSize = 18f;
                        Color prev = GUI.color;
                        GUI.color = (driver.Controller != null && driver.Controller.Tight)
                            ? new Color(1.0f, 0.25f, 0.25f, 1f)
                            : new Color(1.0f, 0.92f, 0.12f, 1f);
                        GUI.DrawTexture(new Rect(sx - dotSize * 0.5f, sy - dotSize * 0.5f, dotSize, dotSize), _circleTex);
                        GUI.color = prev;
                    }
                }
            }

            // Full-width bottom vision telemetry bar
            float barH = 34f;
            Rect barRect = new Rect(0f, Screen.height - barH, Screen.width, barH);
            GUI.DrawTexture(barRect, _bottomBarBgTex);

            Color badgeCol = StateColor(badgeState);
            Color prevCol = GUI.color;
            GUI.color = badgeCol;
            GUI.Label(new Rect(14f, barRect.y, 110f, barH), badgeState, _bottomBarStyle);
            GUI.color = prevCol;

            string detailText = $"{driver.StatusText}   |   {profileLbl}   |   Vision {driver.VisionProcMs:0.0} ms ({driver.VisionFps:0.0} fps)";
            GUI.Label(new Rect(128f, barRect.y, Screen.width - 142f, barH), detailText, _bottomBarStyle);
        }

        private void DrawWheelTelemetryCluster(float topPanelBottom)
        {
            float bottomMargin = (showFullScreenVisionOverlay && !physicsController.ShowingOverview) ? 42f : 12f;
            float panelW = 468f;
            float panelH = 332f;

            // Place at bottom-left when there is vertical room, otherwise cleanly at bottom-right to avoid overlap
            float panelX = Screen.height >= topPanelBottom + panelH + bottomMargin + 16f
                ? 12f
                : Screen.width - panelW - 12f;
            Rect panelRect = new Rect(panelX, Screen.height - panelH - bottomMargin, panelW, panelH);

            GUI.Box(panelRect, GUIContent.none, _panelStyle);

            float x = panelRect.x + 12f;
            float y = panelRect.y + 10f;
            float innerW = panelW - 24f;

            // --- Speedometer Row ---
            float spd = physicsController.ForwardSpeed;
            float absSpd = Mathf.Abs(spd);
            float tgtSpd = physicsController.TargetSpeed;
            float maxSpd = Mathf.Max(0.5f, physicsController.maxForwardSpeed);
            float kmh = absSpd * 3.6f;
            float latG = Mathf.Abs(physicsController.LateralAccel) / 9.81f;

            GUI.Label(new Rect(x, y, 185f, 40f), $"{spd:0.00} m/s", _speedBigStyle);
            GUI.Label(new Rect(x + 190f, y + 4f, 130f, 18f), $"{kmh:0.0} km/h", _labelStyle);
            GUI.Label(new Rect(x + 190f, y + 22f, 145f, 18f), $"Target: {tgtSpd:0.00} m/s", _smallStyle);
            GUI.Label(new Rect(x + 336f, y + 4f, 108f, 18f), $"Lat: {latG:0.00} g", _labelStyle);
            GUI.Label(new Rect(x + 336f, y + 22f, 108f, 18f), $"Hits: {physicsController.CollisionCount}", _smallStyle);
            y += 42f;

            // Speed fill bar + target tick
            Rect spdBar = new Rect(x, y, innerW, 14f);
            GUI.DrawTexture(spdBar, _barBgTex);
            float spdFrac = Mathf.Clamp01(absSpd / maxSpd);
            Color spdCol = spd < -0.05f
                ? new Color(0.95f, 0.45f, 0.98f)
                : Color.Lerp(new Color(0.25f, 0.92f, 0.45f), new Color(1.0f, 0.65f, 0.15f), spdFrac);
            DrawRectFilled(new Rect(spdBar.x, spdBar.y, spdBar.width * spdFrac, spdBar.height), spdCol);
            float tgtFrac = Mathf.Clamp01(Mathf.Abs(tgtSpd) / maxSpd);
            DrawRectFilled(new Rect(spdBar.x + spdBar.width * tgtFrac - 1.5f, spdBar.y - 2f, 3f, spdBar.height + 4f), Color.white);
            y += 22f;

            // --- Steering Gauge ---
            float steerDeg = physicsController.CurrentSteerDeg;
            float maxSteer = Mathf.Max(1f, physicsController.maxSteerAngleDeg);
            string steerDir = steerDeg > 0.2f ? "R" : (steerDeg < -0.2f ? "L" : "C");
            GUI.Label(new Rect(x, y, innerW, 18f), $"STEER: {steerDeg:+0.0;-0.0;0.0} deg {steerDir}   (cmd {physicsController.TargetSteerDeg:+0.0;-0.0;0.0})", _labelStyle);
            y += 20f;

            Rect steerBar = new Rect(x, y, innerW, 12f);
            GUI.DrawTexture(steerBar, _barBgTex);
            float midX = steerBar.x + steerBar.width * 0.5f;
            float steerNorm = Mathf.Clamp(steerDeg / maxSteer, -1f, 1f);
            float fillW = Mathf.Abs(steerNorm) * steerBar.width * 0.5f;
            float fillX = steerNorm >= 0f ? midX : midX - fillW;
            DrawRectFilled(new Rect(fillX, steerBar.y, fillW, steerBar.height), new Color(0.28f, 0.85f, 1.0f));
            DrawRectFilled(new Rect(midX - 1.5f, steerBar.y - 2f, 3f, steerBar.height + 4f), Color.white);
            y += 22f;

            // --- 4-Wheel 2x2 Grid ---
            WheelTelemetry[] wheels = physicsController.WheelStates;
            float gap = 8f;
            float cardW = (innerW - gap) * 0.5f;
            float cardH = 104f;

            for (int i = 0; i < 4 && i < wheels.Length; i++)
            {
                int col = i % 2;
                int row = i / 2;
                Rect card = new Rect(x + col * (cardW + gap), y + row * (cardH + gap), cardW, cardH);
                DrawWheelCard(card, ref wheels[i], isFront: row == 0);
            }
        }

        private void DrawWheelCard(Rect r, ref WheelTelemetry w, bool isFront)
        {
            GUI.DrawTexture(r, _cardBgTex);
            DrawRectOutline(r.x, r.y, r.width, r.height, 1.5f, w.Grounded ? new Color(0.25f, 0.78f, 0.42f, 0.65f) : new Color(0.95f, 0.30f, 0.28f, 0.90f));

            float px = r.x + 8f;
            float py = r.y + 6f;
            float pw = r.width - 16f;

            // Header: wheel name + grounded dot + front steer angle
            Color dotCol = w.Grounded ? new Color(0.28f, 0.96f, 0.45f) : new Color(1.0f, 0.30f, 0.28f);
            DrawRectFilled(new Rect(px, py + 4f, 10f, 10f), dotCol);
            string hdr = isFront ? $"{w.Name}  ({w.SteerAngleDeg:+0.0;-0.0;0.0}\u00b0)" : w.Name;
            GUI.Label(new Rect(px + 15f, py - 1f, pw - 15f, 19f), hdr, _headerStyle);
            py += 21f;

            // RPM & Torque
            GUI.Label(new Rect(px, py, pw, 17f), $"RPM: {w.Rpm:0}   DF: {w.DownforceN:0.0}N", _smallStyle);
            py += 18f;
            GUI.Label(new Rect(px, py, pw, 17f), $"Trq: {w.MotorTorque:+0;-0;0}   Brk: {w.BrakeTorque:0}", _smallStyle);
            py += 18f;

            // Slip (color-coded)
            float maxSlip = Mathf.Max(Mathf.Abs(w.ForwardSlip), Mathf.Abs(w.SidewaysSlip));
            Color slipCol = maxSlip < 0.25f
                ? new Color(0.45f, 0.96f, 0.55f)
                : (maxSlip < 0.55f ? new Color(1.0f, 0.78f, 0.25f) : new Color(1.0f, 0.34f, 0.30f));
            Color prev = GUI.color;
            GUI.color = slipCol;
            GUI.Label(new Rect(px, py, pw, 17f), $"Slip F:{w.ForwardSlip:+0.00;-0.00;0.00} S:{w.SidewaysSlip:+0.00;-0.00;0.00}", _smallStyle);
            GUI.color = prev;
            py += 20f;

            // Suspension compression bar
            GUI.Label(new Rect(px, py - 3f, 40f, 16f), "Susp", _smallStyle);
            Rect compBar = new Rect(px + 42f, py, pw - 42f, 10f);
            GUI.DrawTexture(compBar, _barBgTex);
            float comp = Mathf.Clamp01(w.SuspensionCompression);
            Color compCol = Color.Lerp(new Color(0.28f, 0.85f, 1.0f), new Color(1.0f, 0.60f, 0.18f), comp);
            DrawRectFilled(new Rect(compBar.x, compBar.y, compBar.width * comp, compBar.height), compCol);
        }

        private void OnGUI()
        {
            if (!showHud || driver == null || physicsController == null) return;
            InitStyles();

            DriverCommand cmd = driver.LastCommand;
            PerceptionResult perc = driver.LastPerception;
            NativeLapController ctrl = driver.Controller;
            bool manual = physicsController.ManualOverrideActive;
            string badgeState = manual ? "MANUAL" : cmd.State;
            string profileLbl = driver.IsLocked && driver.Scanner?.Profile != null
                ? driver.Scanner.Profile.ShortLabel
                : $"Scanning ({driver.ScanProgress}/{driver.ScanTotal})";

            bool bridgeMode = driver.IsPythonBridgeMode;
            string modeLabel = bridgeMode ? "MODE: PYTHON VIDEO BRIDGE" : "MODE: NATIVE C#";

            // 1. Draw full-screen Game View vision overlay FIRST so UI panels sit cleanly on top
            if (showFullScreenVisionOverlay && !physicsController.ShowingOverview)
            {
                if (bridgeMode)
                {
                    float barH = 34f;
                    Rect barRect = new Rect(0f, Screen.height - barH, Screen.width, barH);
                    GUI.DrawTexture(barRect, _bottomBarBgTex);

                    Color badgeCol = StateColor(badgeState);
                    Color prevCol = GUI.color;
                    GUI.color = badgeCol;
                    GUI.Label(new Rect(14f, barRect.y, 130f, barH), badgeState, _bottomBarStyle);
                    GUI.color = prevCol;

                    string bridgeDetail = $"{modeLabel}   |   {driver.StatusText}";
                    GUI.Label(new Rect(148f, barRect.y, Screen.width - 162f, barH), bridgeDetail, _bottomBarStyle);
                }
                else
                {
                    DrawFullScreenVisionOverlay(perc, badgeState, profileLbl);
                }
            }

            // 2. Top-Left Control & Tuning Panel (enlarged, collapsible via [-] / [+] or H)
            float topW = controlsExpanded ? 430f : 310f;
            float topH = controlsExpanded ? (bridgeMode ? 360f : 464f) : 92f;
            float topPanelBottom = 12f + topH;
            GUILayout.BeginArea(new Rect(12f, 12f, topW, topH), _panelStyle);

            GUILayout.BeginHorizontal();
            GUI.color = StateColor(badgeState);
            GUILayout.Label($"STATE: {badgeState}", _badgeStyle);
            GUI.color = Color.white;
            if (GUILayout.Button(controlsExpanded ? "[-]" : "[+]", _buttonStyle, GUILayout.Width(40f), GUILayout.Height(24f)))
                controlsExpanded = !controlsExpanded;
            Color prevBtnColor = GUI.backgroundColor;
            GUI.backgroundColor = new Color(0.95f, 0.28f, 0.26f);
            if (GUILayout.Button("Exit", _buttonStyle, GUILayout.Width(56f), GUILayout.Height(24f)))
                QuitApplication();
            GUI.backgroundColor = prevBtnColor;
            GUILayout.EndHorizontal();

            GUI.color = bridgeMode ? new Color(0.40f, 0.88f, 1.0f) : new Color(0.48f, 0.96f, 0.62f);
            GUILayout.Label(modeLabel, _headerStyle);
            GUI.color = Color.white;

            string lapCur = _lapTimerRunning ? $"{Time.time - _currentLapStart:0.0}s" : "--";
            string lapBest = _bestLapTime < 1e6f ? $"{_bestLapTime:0.0}s" : "--";
            GUILayout.Label($"Laps: {_lapCount}   Cur: {lapCur}   Best: {lapBest}", _labelStyle);

            if (controlsExpanded)
            {
                GUILayout.Space(4);
                if (bridgeMode)
                {
                    string udpState = driver.UdpLinkActive ? "ACTIVE" : "WAITING";
                    GUILayout.Label($"MJPEG: {driver.StreamUrl}", _smallStyle);
                    GUILayout.Label($"Clients: {driver.StreamClientCount}   Stream: {driver.StreamFps:0.0} fps   Cam: {(physicsController.ShowingOverview ? "SKY" : "FPV")}", _smallStyle);
                    GUILayout.Label($"UDP Link: {udpState}   Packets: {driver.UdpPacketCount}   Cmd: W={cmd.Steering} S={cmd.Throttle}", _smallStyle);

                    GUILayout.Space(6);
                    GUILayout.BeginHorizontal();
                    if (GUILayout.Button("Mode (M)", _buttonStyle, GUILayout.Height(26f))) driver.ToggleControlMode();
                    if (GUILayout.Button("Reset (R)", _buttonStyle, GUILayout.Height(26f))) physicsController.ResetToSpawn();
                    if (GUILayout.Button("Cam (Tab)", _buttonStyle, GUILayout.Height(26f))) physicsController.ToggleCamera();
                    GUILayout.EndHorizontal();

                    GUILayout.Space(6);
                    GUILayout.Label($"Max Speed: {physicsController.maxForwardSpeed:0.00} m/s", _labelStyle);
                    physicsController.maxForwardSpeed = GUILayout.HorizontalSlider(physicsController.maxForwardSpeed, 1.5f, 5.0f);

                    GUILayout.Label($"Speed / Tick: {driver.speedPerTick:0.000} m/s", _labelStyle);
                    driver.speedPerTick = GUILayout.HorizontalSlider(driver.speedPerTick, 0.09f, 0.20f);

                    GUILayout.Space(6);
                    GUILayout.Label("FPV streams continuously even in Sky view (Tab).", _smallStyle);
                    GUILayout.Label("M: switch mode | WASD: manual | Space: brake | H: panel | Esc: exit", _smallStyle);
                }
                else
                {
                    GUILayout.Label($"Color: {profileLbl}   Chain: {(perc != null ? perc.ChainCount : 0)}", _smallStyle);
                    GUILayout.Label($"Curv: {(perc != null ? perc.Curvature : 0f):+0.00;-0.00;0.00}   Vision: {driver.VisionProcMs:0.0} ms ({driver.VisionFps:0.0} fps)", _smallStyle);

                    GUILayout.Space(6);
                    GUILayout.BeginHorizontal();
                    if (GUILayout.Button(driver.IsArmed ? "Stop (A)" : "Arm (A)", _buttonStyle, GUILayout.Height(26f))) driver.ToggleArm();
                    if (GUILayout.Button("Re-Scan (D)", _buttonStyle, GUILayout.Height(26f))) driver.RescanColors();
                    if (GUILayout.Button("Reset (R)", _buttonStyle, GUILayout.Height(26f))) physicsController.ResetToSpawn();
                    GUILayout.EndHorizontal();

                    GUILayout.BeginHorizontal();
                    if (GUILayout.Button($"Auto-Spd: {(ctrl.AutoSpeed ? "ON" : "OFF")} (U)", _buttonStyle, GUILayout.Height(26f))) driver.ToggleAutoSpeed();
                    if (GUILayout.Button($"Steady: {(ctrl.SteadySpeed ? "ON" : "OFF")}", _buttonStyle, GUILayout.Height(26f))) ctrl.SteadySpeed = !ctrl.SteadySpeed;
                    if (GUILayout.Button("Mode (M)", _buttonStyle, GUILayout.Height(26f))) driver.ToggleControlMode();
                    GUILayout.EndHorizontal();

                    GUILayout.BeginHorizontal();
                    if (GUILayout.Button($"Backup: {(ctrl.BackupEnabled ? "ON" : "OFF")}", _buttonStyle, GUILayout.Height(26f))) ctrl.BackupEnabled = !ctrl.BackupEnabled;
                    if (GUILayout.Button($"Line: {driver.Finder.LineMode}", _buttonStyle, GUILayout.Height(26f))) driver.CycleLineMode();
                    if (GUILayout.Button("Cam (Tab)", _buttonStyle, GUILayout.Height(26f))) physicsController.ToggleCamera();
                    GUILayout.EndHorizontal();

                    GUILayout.Space(6);
                    GUILayout.Label($"Steer Gain: {ctrl.Gain:0}", _labelStyle);
                    ctrl.Gain = GUILayout.HorizontalSlider(ctrl.Gain, 60f, 400f);

                    GUILayout.Label($"Speed Shift: {ctrl.SpeedShift:+0;-0;0}   (Flex: {(driver.Finder.FlexDashes ? "ON" : "OFF")})", _labelStyle);
                    ctrl.SpeedShift = Mathf.RoundToInt(GUILayout.HorizontalSlider(ctrl.SpeedShift, -10f, 20f));

                    GUILayout.Label($"Max Speed: {physicsController.maxForwardSpeed:0.00} m/s", _labelStyle);
                    physicsController.maxForwardSpeed = GUILayout.HorizontalSlider(physicsController.maxForwardSpeed, 1.5f, 5.0f);

                    GUILayout.Label($"Speed / Tick: {driver.speedPerTick:0.000} m/s", _labelStyle);
                    driver.speedPerTick = GUILayout.HorizontalSlider(driver.speedPerTick, 0.09f, 0.20f);

                    GUILayout.Space(4);
                    GUILayout.Label("M: mode | WASD/Arrows: manual | Space: brake | H: panel | Esc: exit", _smallStyle);
                }
            }
            GUILayout.EndArea();

            // 3. Enlarged Speedometer, Steer Gauge & 4-Wheel Telemetry
            if (showWheelTelemetry)
                DrawWheelTelemetryCluster(topPanelBottom);

            // 4. Top-Right Vision PIP (only when viewing Overview Camera via Tab in Native C# mode)
            if (!bridgeMode && showVisionPip && physicsController.ShowingOverview && driver.OverlayTexture != null)
            {
                float pipW = 360f;
                float pipH = 202f;
                Rect pipRect = new Rect(Screen.width - pipW - 12f, 12f, pipW + 8f, pipH + 34f);
                GUI.Box(pipRect, GUIContent.none, _panelStyle);
                GUI.DrawTexture(new Rect(pipRect.x + 4f, pipRect.y + 4f, pipW, pipH), driver.OverlayTexture, ScaleMode.ScaleToFit);
                GUI.Label(new Rect(pipRect.x + 8f, pipRect.y + pipH + 8f, pipW - 8f, 22f), driver.StatusText, _smallStyle);
            }
        }
    }
}
