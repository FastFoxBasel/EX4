using System;
using System.Collections.Generic;

namespace RCCar.Native
{
    public enum LineMode
    {
        Off = 0,
        Inside = 1,
        Racing = 2
    }

    /// <summary>
    /// Tuning constants and shared pure-C# data models matching
    /// Assets/DrivepythoonCode/modular_driver/config.py and drive_auto.py.
    /// Zero UnityEngine dependency so perception/control can be tested offline.
    /// </summary>
    public static class NativeDriverConfig
    {
        // Protocol / steering center
        public const int Center = 112;            // 0x70 trimmed center
        public const int ThrottleStop = 128;      // 0x80 motor off
        public const int ThrottleStraight = 144;  // THROTTLE_STOP + 16
        public const float ThrottleRampPerFrame = 2f;
        public const float TurnSpeedFraction = 0.85f;
        public const bool SteadySpeed = true;
        public const float TurnBoost = 4f;
        public const int DefaultSpeedShift = 4;

        // Three-point backup manoeuvre (drive_auto.py defaults)
        public const bool BackupEnabled = true;
        public const float BackupAfterSeconds = 0.5f;
        public const float BackupStopSeconds = 0.30f;
        public const float BackupReverseSeconds = 0.40f;
        public const float BackupSettleSeconds = 0.20f;
        public const int BackupSpeedStep = 12;
        public const int BackupSpeedLevel = 3;
        public const float BackupCooldownSeconds = 1.5f;
        public const int BackupMaxRepeats = 3;

        // Camera model & mat geometry
        public const int WorkWidth = 424;
        public const float FocalFraction = 0.36f;
        public const float HorizonFraction = 0.57f;
        public const bool HorizonTracking = true;
        public const float HorizonStep = 0.025f;
        public const float HorizonMin = 0.48f;
        public const float HorizonMax = 0.68f;
        public const int CropMarginPx = 2;

        public const float NominalPeriod = 1.8f;
        public const float P = NominalPeriod;
        public const float DashLenMax = 0.75f;
        public const float DashLenMin = 0.20f;
        public const float DashThickMax = 0.30f;
        public const float RoadHalfWidth = 3.3f;

        // Steering & dynamic gain (drive_auto.py default_gain = 224.0)
        public const float GainMax = 600f;
        public const float DefaultGain = 224f;
        public const int DefaultTrim = 0;
        public const int SteerLockTicks = 96;
        public const int TurnTrimTicks = 16;
        public const float TurnTrimMin = 0.15f;
        public const float TurnTrimFull = 0.50f;

        public const float StraightTolerance = 0.9f * P;
        public const float StraightFollow = 0.30f;
        public const float SteerSmoothing = 0.75f;
        public const float SteerSlewPerFrame = 60f;
        public const float Lookahead = 2.0f * P;

        public const float GainStraightFactor = 0.40f;
        public const float GainTurnFactor = 1.40f;
        public const float BendFullTurnDeg = 60f;
        public const float BendFullCurvature = 0.30f;
        public const float BendRise = 0.50f;
        public const float BendFall = 0.15f;
        public const float TightBend = 0.85f;
        public const float TightMinCurv = 0.22f;
        public const float TightStraightIgnoreDeg = 10f;
        public const float SpeedSlowCurvature = 0.30f;
        public const float SpeedFastCurvature = 0.08f;

        // Auto-speed
        public const bool AutoSpeed = false;
        public const int AutoSpeedMinShift = -4;
        public const int AutoSpeedMaxShift = 10;
        public const int AutoSpeedShiftFloor = -10;
        public const int AutoSpeedShiftCeil = 30;
        public const float AutoSpeedEndZ = 2.0f * P;
        public const float AutoSpeedOpenZ = 3.8f * P;
        public const float AutoSpeedStraightCurv = 0.06f;
        public const float AutoSpeedCurveCurv = 0.26f;
        public const float AutoSpeedTurnLowDeg = 6f;
        public const float AutoSpeedTurnHighDeg = 30f;
        public const float AutoSpeedRise = 0.15f;
        public const float AutoSpeedFall = 0.60f;

        // Racing line through corners
        public const float HugOutside = 0.8f * P;
        public const float HugInside = 1.3f * P;
        public const float HugMinRadius = 1.0f * P;
        public const float TurnInDist = 2.5f * P;
        public const float CornerLocalDeg = 15f;
        public const float HugStartDeg = 8f;
        public const float HugFullDeg = 35f;
        public const float HugAttack = 0.25f;
        public const float HugRelease = 0.08f;

        // Lost-line recovery & turn commitment
        public const float RecoverRange = 1.6f * P;
        public const float RecoverDeadband = 0.35f * P;
        public const float RecoverSidewaysDeg = 65f;
        public const float RecoverCorridor = 1.5f * P;
        public const float RecoverLockFraction = 1.0f;
        public const float TurnMemoryRate = 0.15f;
        public const float TurnMemoryMin = 0.15f;

        public const float CommitMin = 0.35f;
        public const float CommitAfterSeconds = 0.20f;
        public const float CommitCounterCurv = 0.08f;
        public const float CommitCounterCurvDash = 0.02f;
        public const float LeadTolerance = 0.25f;
        public const float LeadMinDash = 0.20f;
        public const int CommitReleaseFrames = 3;
        public const int CommitOverrideChain = 4;
        public const float CommitMaxSeconds = 8.0f;
        public const int ShortChain = 2;
        public const float CoastSeconds = 0.35f;

        // Shared dash detection & chaining thresholds
        public const float MaxRange = 4.5f * P;
        public const float SeedRange = 2.6f * P;
        public const float ShapeRange = 2.8f * P;
        public const float MinContrast = 1.60f;
        public const int MaxChain = 8;
        public const int ChainBeam = 3;
        public const int ChainBranch = 3;
        public const float DashArea = (0.47f * P) * (0.12f * P);
        public const float SizeMinFraction = 0.20f;

        public const float RoadSideOffset = 0.45f * P;
        public const float GapSideOffset = 0.35f * P;
        public const float GapRelMax = 1.20f;
        public const float RoadOkFraction = 0.65f;

        public const float LinkTol = 0.35f;
        public const float FirstLinkTol = 0.45f;
        public const float FirstLinkMaxDeg = 65f;
        public const float FirstLinkTurnDeg = 110f;
        public const float TurnHintWeight = 1.5f;
        public const float JoinAhead = 1.0f * P;
        public const float LinkMaxDeg = 45f;
        public const float DashAxisMaxDeg = 35f;
        public const float ZigzagDeg = 15f;
        public const float ChainTurnMaxDeg = 135f;
        public const float PrevPathGate = 1.0f * P;

        // Auto-color CIE Lab constants
        public const int AutoScanConfirmFrames = 10;
        public const int AutoScanWindow = 15;
        public const int AutoScanMinChain = 2;
        public const float AutoMinColorSep = 35f;
        public const float AutoMaxDashChroma = 45f;
        public const float AutoRoadScoreBase = 40f;
        public const float AutoDashScorePeak = 230f;
        public const float AutoOrthoFree = 20f;
        public const float AutoOrthoPenalty = 1.2f;
        public const float AutoLoThr = 118f;
        public const float AutoHiThr = 162f;
        public const float AutoGapAbsMargin = 14f;
        public const float AutoRoadLTol = 45f;
        public const float AutoRoadAbTol = 28f;
        public const float AutoRoadScoreMax = 105f;
        public const float AutoRoadDriftMax = 25f;

        // Flexible dash mode
        public const bool FlexDashes = false;
        public const float FlexLenMinScale = 0.40f;
        public const float FlexLenMaxScale = 2.50f;
        public const float FlexSizeMinScale = 0.50f;
        public const float FlexDistMin = 0.35f;
        public const float FlexDistMax = 2.80f;

        public static int ClampByte(int v, int lo, int hi)
        {
            if (v < lo) return lo;
            if (v > hi) return hi;
            return v;
        }

        public static float Clamp(float v, float lo, float hi)
        {
            if (v < lo) return lo;
            if (v > hi) return hi;
            return v;
        }

        public static double Clamp(double v, double lo, double hi)
        {
            if (v < lo) return lo;
            if (v > hi) return hi;
            return v;
        }
    }

    public struct Vec2f
    {
        public float x;
        public float y;

        public Vec2f(float x, float y)
        {
            this.x = x;
            this.y = y;
        }

        public static Vec2f operator +(Vec2f a, Vec2f b) => new Vec2f(a.x + b.x, a.y + b.y);
        public static Vec2f operator -(Vec2f a, Vec2f b) => new Vec2f(a.x - b.x, a.y - b.y);
        public static Vec2f operator *(Vec2f a, float s) => new Vec2f(a.x * s, a.y * s);
        public float Length() => (float)Math.Sqrt(x * x + y * y);
    }

    public struct LabColor
    {
        public float L;
        public float a;
        public float b;

        public LabColor(float l, float a, float b)
        {
            this.L = l;
            this.a = a;
            this.b = b;
        }

        public static float Distance(LabColor p, LabColor q)
        {
            float dl = p.L - q.L;
            float da = p.a - q.a;
            float db = p.b - q.b;
            return (float)Math.Sqrt(dl * dl + da * da + db * db);
        }
    }

    public sealed class Dash
    {
        public int Id;
        public float x;        // image X (work resolution, top-down)
        public float y;        // image Y (work resolution, top-down)
        public int bx;         // bounding box left
        public int by;         // bounding box top
        public int w;
        public int h;
        public int area;
        public float X;        // ground X (right positive, camera heights)
        public float Z;        // ground Z (forward positive, camera heights)
        public float ux;       // unit vector along dash, ground plane
        public float uz;
        public float elong;    // length / thick
        public float contrast;
        public bool clipped;
        public bool bottom;
        public bool oriented;
        public float length;
        public bool reachable = true;
    }

    public sealed class ColorProfile
    {
        public string Polarity;     // "bright" or "dark"
        public LabColor RoadLab;
        public LabColor DashLab;
        public byte RoadR, RoadG, RoadB;
        public byte DashR, DashG, DashB;
        public string RoadName;
        public string DashName;
        public float ColorSep;

        public string ShortLabel => $"{DashName} on {RoadName}";
    }

    public struct RejectInfo
    {
        public float x;
        public float y;
        public string reason;

        public RejectInfo(float x, float y, string reason)
        {
            this.x = x;
            this.y = y;
            this.reason = reason;
        }
    }

    public sealed class PerceptionResult
    {
        public int WorkWidth;
        public int WorkHeight;
        public List<Dash> Dashes = new List<Dash>();
        public List<Dash> Chain = new List<Dash>();
        public List<Vec2f> Path = new List<Vec2f>();
        public bool HasTarget;
        public Vec2f Target;          // (X, Z) ground plane
        public float Curvature;       // + = right
        public float TurnAhead;       // rad, + = right
        public float Contrast;
        public float RoadV;
        public double ProcMs;
        public GroundCameraModel Cam;
        public List<RejectInfo> Rejects = new List<RejectInfo>();
        public float HugOffset;
        public string HugPhase = "";
        public bool PathBlocked;
        public float Lead;
        public byte[] ScoreMask;      // optional grayscale score [0..255]

        public int ChainCount => Chain.Count;
    }

    public sealed class ScanResult
    {
        public ColorProfile LockedProfile;
        public PerceptionResult PreviewPerc;
        public string StatusText;
        public int Progress;
        public int Total;
        public string LeadingPolarity;
        public float BestHorizon = NativeDriverConfig.HorizonFraction;
    }

    public struct DriverCommand
    {
        public int Steering;          // 0..255 (Center = 112)
        public int Throttle;          // 0..255 (ThrottleStop = 128)
        public float SteerNorm;       // -1..+1
        public int ThrottleDelta;     // Throttle - ThrottleStop
        public string State;
        public string Detail;

        public DriverCommand(int steering, int throttle, float steerNorm, string state, string detail)
        {
            Steering = steering;
            Throttle = throttle;
            SteerNorm = steerNorm;
            ThrottleDelta = throttle - NativeDriverConfig.ThrottleStop;
            State = state;
            Detail = detail;
        }
    }
}
