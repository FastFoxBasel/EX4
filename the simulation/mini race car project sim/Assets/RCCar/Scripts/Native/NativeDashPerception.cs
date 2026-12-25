using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace RCCar.Native
{
    /// <summary>
    /// CIE Lab color conversion matching OpenCV's 8-bit Lab convention (L in [0..255], a/b centered at 128).
    /// </summary>
    public static class ColorLab
    {
        private static readonly float[] SrgbToLinear = BuildSrgbLut();

        private static float[] BuildSrgbLut()
        {
            var lut = new float[256];
            for (int i = 0; i < 256; i++)
            {
                float c = i / 255f;
                lut[i] = c <= 0.04045f ? c / 12.92f : (float)Math.Pow((c + 0.055f) / 1.055f, 2.4);
            }
            return lut;
        }

        public static void RgbToOpenCvLab(byte r, byte g, byte b, out float L, out float a, out float bLab)
        {
            float rl = SrgbToLinear[r];
            float gl = SrgbToLinear[g];
            float bl = SrgbToLinear[b];

            // sRGB D65 -> XYZ normalized by D65 white (0.950456, 1.0, 1.088754)
            float x = (0.412453f * rl + 0.357580f * gl + 0.180423f * bl) / 0.950456f;
            float y = (0.212671f * rl + 0.715160f * gl + 0.072169f * bl);
            float z = (0.019334f * rl + 0.119193f * gl + 0.950227f * bl) / 1.088754f;

            float fx = LabF(x);
            float fy = LabF(y);
            float fz = LabF(z);

            float lStar = y > 0.008856f ? 116f * fy - 16f : 903.3f * y;
            float aStar = 500f * (fx - fy);
            float bStar = 200f * (fy - fz);

            L = NativeDriverConfig.Clamp(lStar * 2.55f, 0f, 255f);
            a = NativeDriverConfig.Clamp(aStar + 128f, 0f, 255f);
            bLab = NativeDriverConfig.Clamp(bStar + 128f, 0f, 255f);
        }

        private static float LabF(float t)
        {
            return t > 0.008856f ? (float)Math.Pow(t, 1.0 / 3.0) : (7.787f * t + 16f / 116f);
        }

        public static void LabToRgb(LabColor lab, out byte r, out byte g, out byte b)
        {
            float lStar = lab.L / 2.55f;
            float aStar = lab.a - 128f;
            float bStar = lab.b - 128f;

            float fy = (lStar + 16f) / 116f;
            float fx = fy + aStar / 500f;
            float fz = fy - bStar / 200f;

            float x = 0.950456f * LabFInv(fx);
            float y = LabFInv(fy);
            float z = 1.088754f * LabFInv(fz);

            float rl = 3.240479f * x - 1.537150f * y - 0.498535f * z;
            float gl = -0.969256f * x + 1.875992f * y + 0.041556f * z;
            float bl = 0.055648f * x - 0.204043f * y + 1.057311f * z;

            r = LinearToSrgbByte(rl);
            g = LinearToSrgbByte(gl);
            b = LinearToSrgbByte(bl);
        }

        private static float LabFInv(float f)
        {
            float f3 = f * f * f;
            return f3 > 0.008856f ? f3 : (f - 16f / 116f) / 7.787f;
        }

        private static byte LinearToSrgbByte(float c)
        {
            c = NativeDriverConfig.Clamp(c, 0f, 1f);
            float s = c <= 0.0031308f ? c * 12.92f : 1.055f * (float)Math.Pow(c, 1.0 / 2.4) - 0.055f;
            int iv = (int)Math.Round(s * 255f);
            return (byte)NativeDriverConfig.ClampByte(iv, 0, 255);
        }

        public static string DescribeColorLab(LabColor lab)
        {
            float da = lab.a - 128f;
            float db = lab.b - 128f;
            float chroma = (float)Math.Sqrt(da * da + db * db);
            if (chroma < 16f)
            {
                if (lab.L < 55f) return "BLACK";
                if (lab.L < 105f) return "DARK GREY";
                if (lab.L < 165f) return "GREY";
                if (lab.L < 210f) return "LIGHT GREY";
                return "WHITE";
            }
            double ang = Math.Atan2(db, da) * (180.0 / Math.PI);
            if (ang < 0.0) ang += 360.0;
            if (ang >= 330.0 || ang < 42.0) return "REDDISH";
            if (ang < 70.0) return (lab.L > 135f && chroma < 40f) ? "TAN" : "ORANGE";
            if (ang < 115.0) return "YELLOWISH";
            if (ang < 175.0) return "GREENISH";
            if (ang < 225.0) return "CYAN";
            if (ang < 285.0) return "BLUISH";
            return "PURPLISH";
        }

        public static ColorProfile MakeProfile(string polarity, LabColor roadLab, LabColor dashLab)
        {
            float sep = LabColor.Distance(roadLab, dashLab);
            LabToRgb(roadLab, out byte rr, out byte rg, out byte rb);
            LabToRgb(dashLab, out byte dr, out byte dg, out byte db);
            return new ColorProfile
            {
                Polarity = polarity,
                RoadLab = roadLab,
                DashLab = dashLab,
                RoadR = rr, RoadG = rg, RoadB = rb,
                DashR = dr, DashG = dg, DashB = db,
                RoadName = DescribeColorLab(roadLab),
                DashName = polarity == "bright" ? "WHITE" : "BLACK",
                ColorSep = sep
            };
        }

        public static float Median(List<float> values)
        {
            int n = values.Count;
            if (n == 0) return 0f;
            values.Sort();
            if ((n & 1) == 1) return values[n / 2];
            return 0.5f * (values[n / 2 - 1] + values[n / 2]);
        }

        public static float Percentile(List<float> sortedValues, float p)
        {
            int n = sortedValues.Count;
            if (n == 0) return 0f;
            if (n == 1) return sortedValues[0];
            float idx = NativeDriverConfig.Clamp(p, 0f, 1f) * (n - 1);
            int lo = (int)Math.Floor(idx);
            int hi = Math.Min(n - 1, lo + 1);
            float t = idx - lo;
            return sortedValues[lo] * (1f - t) + sortedValues[hi] * t;
        }
    }

    /// <summary>
    /// Native C# port of AdaptiveDashFinder (perception_auto.py) + BaseDashFinder (perception_base.py).
    /// Expects a top-down RGB24 cropped band matching camera.py's PreparedFrame.
    /// Pre-allocates working arrays to minimize per-frame GC allocations.
    /// </summary>
    public sealed class AdaptiveDashFinder
    {
        public GroundCameraModel Cam { get; private set; }
        public float Horizon { get; private set; } = NativeDriverConfig.HorizonFraction;
        public float? RoadV { get; private set; }
        public List<Vec2f> PrevPath { get; private set; }
        public ColorProfile Profile { get; private set; }

        public LineMode LineMode = LineMode.Off;
        public float TurnHint = 0f;
        public bool FlexDashes = NativeDriverConfig.FlexDashes;
        public float CenterAdjustPct = 0f;

        private LabColor _activeRoadLab;
        private bool _allowDrift = true;
        private int _prevPathAge = 99;
        private int _frameCount;
        private float _hug;
        private string _hugPhase = "";
        private float _free;
        private float _lead;

        // Reusable image buffers
        private int _bufW;
        private int _bufH;
        private float[] _labL;
        private float[] _labA;
        private float[] _labB;
        private float[] _labSL;
        private float[] _labSA;
        private float[] _labSB;
        private byte[] _scoreU8;
        private float[] _scoreS;
        private int[] _labels;
        private int[] _bfsQueue;
        private byte[] _dilateTmp;
        private byte[] _outerMask;
        private int[] _rowPref;

        // Scratch lists
        private readonly List<float> _scratchA = new List<float>(2048);
        private readonly List<float> _scratchB = new List<float>(2048);
        private readonly List<float> _scratchC = new List<float>(2048);
        private readonly List<float> _scratchScores = new List<float>(4096);
        private readonly List<int> _blobMinX = new List<int>(64);
        private readonly List<int> _blobMinY = new List<int>(64);
        private readonly List<int> _blobMaxX = new List<int>(64);
        private readonly List<int> _blobMaxY = new List<int>(64);
        private readonly List<int> _blobArea = new List<int>(64);
        private readonly List<double> _blobSumX = new List<double>(64);
        private readonly List<double> _blobSumY = new List<double>(64);
        private readonly List<bool> _blobHasHi = new List<bool>(64);
        private readonly Dictionary<long, bool> _gapCache = new Dictionary<long, bool>(128);

        internal float[] LabL => _labL;
        internal float[] LabA => _labA;
        internal float[] LabB => _labB;
        internal float[] ScoreS => _scoreS;
        internal int BufferWidth => _bufW;
        internal int BufferHeight => _bufH;

        public AdaptiveDashFinder(ColorProfile profile = null)
        {
            if (profile != null)
                SetProfile(profile, allowDrift: true);
        }

        public void SetProfile(ColorProfile profile, bool allowDrift = true)
        {
            Profile = profile;
            _activeRoadLab = profile.RoadLab;
            _allowDrift = allowDrift;
            RoadV = null;
            PrevPath = null;
            _prevPathAge = 99;
        }

        public void ClearProfile()
        {
            Profile = null;
            RoadV = null;
            PrevPath = null;
            _prevPathAge = 99;
        }

        public void SetHorizon(float fraction)
        {
            Horizon = fraction;
            Cam?.SetHorizon(fraction);
            PrevPath = null;
        }

        private void EnsureBuffers(int width, int height)
        {
            if (_bufW == width && _bufH == height && _labL != null)
                return;
            _bufW = width;
            _bufH = height;
            int n = width * height;
            _labL = new float[n];
            _labA = new float[n];
            _labB = new float[n];
            _labSL = new float[n];
            _labSA = new float[n];
            _labSB = new float[n];
            _scoreU8 = new byte[n];
            _scoreS = new float[n];
            _labels = new int[n];
            _bfsQueue = new int[n];
            _dilateTmp = new byte[1];
            _outerMask = new byte[1];
            _rowPref = new int[1];
        }

        private void PrepareDetectionBuffers(byte[] workRgb, int width, int height)
        {
            EnsureBuffers(width, height);
            int n = width * height;

            bool hasProfile = Profile != null;
            float rL = _activeRoadLab.L, rA = _activeRoadLab.a, rB = _activeRoadLab.b;
            float dL = 0f, dA = 0f, dB = 0f;
            float vL = 0f, vA = 0f, vB = 0f;
            float denom = NativeDriverConfig.AutoMinColorSep * NativeDriverConfig.AutoMinColorSep;

            if (hasProfile)
            {
                dL = Profile.DashLab.L;
                dA = Profile.DashLab.a;
                dB = Profile.DashLab.b;
                vL = dL - rL;
                vA = dA - rA;
                vB = dB - rB;
                denom = Math.Max(vL * vL + vA * vA + vB * vB, denom);
            }

            const float scoreSpan = NativeDriverConfig.AutoDashScorePeak - NativeDriverConfig.AutoRoadScoreBase;
            const float orthoFree = NativeDriverConfig.AutoOrthoFree;
            const float orthoPenScale = NativeDriverConfig.AutoOrthoPenalty;
            const float maxChroma = NativeDriverConfig.AutoMaxDashChroma;

            for (int i = 0; i < n; i++)
            {
                int p = i * 3;
                ColorLab.RgbToOpenCvLab(workRgb[p], workRgb[p + 1], workRgb[p + 2], out float L, out float a, out float b);
                _labL[i] = L;
                _labA[i] = a;
                _labB[i] = b;

                if (!hasProfile)
                {
                    // Fallback luminance score if no profile is set
                    _scoreU8[i] = (byte)NativeDriverConfig.ClampByte((int)Math.Round(L), 0, 255);
                }
                else
                {
                    float diffL = L - rL;
                    float diffA = a - rA;
                    float diffB = b - rB;
                    float t = (diffL * vL + diffA * vA + diffB * vB) / denom;
                    float pL = diffL - t * vL;
                    float pA = diffA - t * vA;
                    float pB = diffB - t * vB;
                    float rPerp = (float)Math.Sqrt(pL * pL + pA * pA + pB * pB);

                    float daErr = a - dA;
                    float dbErr = b - dB;
                    float dashAbErr = (float)Math.Sqrt(daErr * daErr + dbErr * dbErr);

                    float orthoPen = rPerp > orthoFree ? (rPerp - orthoFree) * orthoPenScale : 0f;
                    float chromaPen = dashAbErr > maxChroma ? (dashAbErr - maxChroma) * orthoPenScale : 0f;

                    float sc = NativeDriverConfig.AutoRoadScoreBase + scoreSpan * t - orthoPen - chromaPen;
                    _scoreU8[i] = (byte)NativeDriverConfig.ClampByte((int)Math.Round(sc), 0, 255);
                }
            }

            // 3x3 box blur for _labS and _scoreS (clamped border)
            for (int y = 0; y < height; y++)
            {
                int y0 = y > 0 ? y - 1 : 0;
                int y1 = y < height - 1 ? y + 1 : height - 1;
                for (int x = 0; x < width; x++)
                {
                    int x0 = x > 0 ? x - 1 : 0;
                    int x1 = x < width - 1 ? x + 1 : width - 1;
                    float sL = 0f, sA = 0f, sB = 0f, sSc = 0f;
                    int cnt = 0;
                    for (int yy = y0; yy <= y1; yy++)
                    {
                        int row = yy * width;
                        for (int xx = x0; xx <= x1; xx++)
                        {
                            int idx = row + xx;
                            sL += _labL[idx];
                            sA += _labA[idx];
                            sB += _labB[idx];
                            sSc += _scoreU8[idx];
                            cnt++;
                        }
                    }
                    float inv = 1f / cnt;
                    int outIdx = y * width + x;
                    _labSL[outIdx] = sL * inv;
                    _labSA[outIdx] = sA * inv;
                    _labSB[outIdx] = sB * inv;
                    _scoreS[outIdx] = sSc * inv;
                }
            }
        }

        private void UpdateRoadModel(GroundCameraModel cam)
        {
            int w = cam.Width;
            int h = cam.Height;
            int row = Math.Max(0, (int)(cam.FullHeight * 0.72f - cam.CropTop));
            if (row >= h) row = Math.Max(0, h - 1);

            _scratchScores.Clear();
            for (int y = row; y < h; y += 2)
            {
                int off = y * w;
                for (int x = 0; x < w; x += 2)
                    _scratchScores.Add(_scoreU8[off + x]);
            }
            if (_scratchScores.Count > 0)
            {
                _scratchScores.Sort();
                float refV = ColorLab.Percentile(_scratchScores, 0.35f);
                RoadV = RoadV.HasValue ? 0.7f * RoadV.Value + 0.3f * refV : refV;
            }
            else if (!RoadV.HasValue)
            {
                RoadV = NativeDriverConfig.AutoRoadScoreBase;
            }

            if (!_allowDrift || Profile == null || row >= h - 2)
                return;

            float baseL = Profile.RoadLab.L;
            float baseA = Profile.RoadLab.a;
            float baseB = Profile.RoadLab.b;
            _scratchA.Clear();
            for (int y = row; y < h; y += 2)
            {
                int off = y * w;
                for (int x = 0; x < w; x += 2)
                {
                    int idx = off + x;
                    float da = _labA[idx] - baseA;
                    float db = _labB[idx] - baseB;
                    if (Math.Sqrt(da * da + db * db) <= NativeDriverConfig.AutoRoadAbTol &&
                        _scoreS[idx] <= NativeDriverConfig.AutoRoadScoreMax)
                    {
                        _scratchA.Add(_labL[idx]);
                    }
                }
            }
            if (_scratchA.Count >= 50)
            {
                float medL = ColorLab.Median(_scratchA);
                float newL = 0.85f * _activeRoadLab.L + 0.15f * medL;
                _activeRoadLab.L = NativeDriverConfig.Clamp(
                    newL,
                    baseL - NativeDriverConfig.AutoRoadDriftMax,
                    baseL + NativeDriverConfig.AutoRoadDriftMax);
            }
        }

        public PerceptionResult Find(byte[] workRgb, int width, int height, float fullHeight, float cropTop, bool wantMask = false)
        {
            var sw = Stopwatch.StartNew();

            if (Cam == null || Cam.Width != width || Cam.Height != height ||
                Math.Abs(Cam.FullHeight - fullHeight) > 0.1f || Math.Abs(Cam.CropTop - cropTop) > 0.1f)
            {
                Cam = new GroundCameraModel(width, height, Horizon, fullHeight, cropTop);
                PrevPath = null;
            }

            PrepareDetectionBuffers(workRgb, width, height);
            UpdateRoadModel(Cam);

            var rejects = new List<RejectInfo>(32);
            List<Dash> dashes = FindCandidates(Cam, rejects);
            List<Dash> chain = BuildChain(dashes);

            _frameCount++;
            if (NativeDriverConfig.HorizonTracking && (chain.Count < 3 || _frameCount % 5 == 0))
            {
                float baseH = Cam.Horizon;
                float bestH = baseH;
                float bestQ = ChainQuality(chain);
                List<Dash> bestDashes = dashes;
                List<Dash> bestChain = chain;
                List<RejectInfo> bestRejects = rejects;

                float[] steps = { -NativeDriverConfig.HorizonStep, NativeDriverConfig.HorizonStep };
                for (int i = 0; i < steps.Length; i++)
                {
                    float h = NativeDriverConfig.Clamp(baseH + steps[i], NativeDriverConfig.HorizonMin, NativeDriverConfig.HorizonMax);
                    if (Math.Abs(h - baseH) < 1e-5f)
                        continue;
                    Cam.SetHorizon(h);
                    var r2 = new List<RejectInfo>(32);
                    List<Dash> d2 = FindCandidates(Cam, r2);
                    List<Dash> c2 = BuildChain(d2);
                    float q2 = ChainQuality(c2);
                    if (c2.Count >= 2 && q2 > bestQ + 0.3f)
                    {
                        bestQ = q2;
                        bestH = h;
                        bestDashes = d2;
                        bestChain = c2;
                        bestRejects = r2;
                    }
                }

                dashes = bestDashes;
                chain = bestChain;
                rejects = bestRejects;
                if (chain.Count < 2)
                    bestH += NativeDriverConfig.Clamp(NativeDriverConfig.HorizonFraction - bestH, -0.01f, 0.01f);
                Cam.SetHorizon(bestH);
                Horizon = bestH;
            }

            ComputePursuit(chain, out List<Vec2f> path, out bool hasTarget, out Vec2f target, out float curvature, out float turnAhead);

            if (chain.Count >= 2)
            {
                PrevPath = new List<Vec2f>(chain.Count);
                for (int i = 0; i < chain.Count; i++)
                    PrevPath.Add(new Vec2f(chain[i].X, chain[i].Z));
                _prevPathAge = 0;
            }
            else
            {
                _prevPathAge++;
                if (_prevPathAge > 8)
                    PrevPath = null;
            }

            float contrast = 0f;
            if (chain.Count > 0)
            {
                for (int i = 0; i < chain.Count; i++) contrast += chain[i].contrast;
                contrast /= chain.Count;
            }

            byte[] maskCopy = null;
            if (wantMask)
            {
                maskCopy = new byte[width * height];
                Buffer.BlockCopy(_scoreU8, 0, maskCopy, 0, maskCopy.Length);
            }

            sw.Stop();
            return new PerceptionResult
            {
                WorkWidth = width,
                WorkHeight = height,
                Dashes = dashes,
                Chain = chain,
                Path = path,
                HasTarget = hasTarget,
                Target = target,
                Curvature = curvature,
                TurnAhead = turnAhead,
                Contrast = contrast,
                RoadV = RoadV ?? 0f,
                ProcMs = sw.Elapsed.TotalMilliseconds,
                Cam = Cam,
                Rejects = rejects,
                HugOffset = _hug + _free,
                HugPhase = _hugPhase,
                PathBlocked = false,
                Lead = _lead,
                ScoreMask = maskCopy
            };
        }

        internal float ChainQuality(List<Dash> chain)
        {
            if (chain.Count < 2) return chain.Count;
            if (FlexDashes) return chain.Count;

            float p = NativeDriverConfig.P;
            int m = chain.Count - 1;
            float sum = 0f;
            var sp = new float[m];
            for (int i = 0; i < m; i++)
            {
                float dx = chain[i + 1].X - chain[i].X;
                float dz = chain[i + 1].Z - chain[i].Z;
                float dist = (float)Math.Sqrt(dx * dx + dz * dz);
                int n = Math.Max(1, (int)Math.Round(dist / p));
                sp[i] = (dist / n) / p;
                sum += sp[i];
            }
            float mean = sum / m;
            float varSum = 0f;
            for (int i = 0; i < m; i++)
            {
                float d = sp[i] - mean;
                varSum += d * d;
            }
            float std = (float)Math.Sqrt(varSum / m);
            return chain.Count - 3.0f * (std / Math.Max(mean, 1e-3f)) - Math.Abs(mean - 1.0f);
        }

        private float? RoadFraction(float[] xs, float[] zs, int count)
        {
            if (Cam == null || Profile == null) return null;
            int w = Cam.Width;
            int h = Cam.Height;
            int minY = Math.Max(0, (int)Cam.Yh + 2);
            float rL = _activeRoadLab.L, rA = _activeRoadLab.a, rB = _activeRoadLab.b;
            float tolL = Math.Max(NativeDriverConfig.AutoRoadLTol, 0.45f * Math.Abs(Profile.DashLab.L - rL));
            float tolAb = NativeDriverConfig.AutoRoadAbTol;
            float maxScore = NativeDriverConfig.AutoRoadScoreMax;

            int valid = 0, ok = 0;
            for (int i = 0; i < count; i++)
            {
                Cam.ToImage(xs[i], zs[i], out float fx, out float fy);
                int xi = (int)Math.Round(fx);
                int yi = (int)Math.Round(fy);
                if (xi < 0 || xi >= w || yi < minY || yi >= h) continue;
                valid++;
                int idx = yi * w + xi;
                if (Math.Abs(_labSL[idx] - rL) <= tolL &&
                    _scoreS[idx] <= maxScore)
                {
                    float da = _labSA[idx] - rA;
                    float db = _labSB[idx] - rB;
                    if (Math.Sqrt(da * da + db * db) <= tolAb)
                        ok++;
                }
            }
            if (valid == 0) return null;
            return (float)ok / valid;
        }

        private bool SidesAreRoad(float mx, float mz, float ux, float uz)
        {
            float nx = uz, nz = -ux;
            float p = NativeDriverConfig.P;
            float sideOff = NativeDriverConfig.RoadSideOffset;
            float[] along = { -0.15f * p, 0f, 0.15f * p };
            float[] xs = new float[3];
            float[] zs = new float[3];
            for (int s = -1; s <= 1; s += 2)
            {
                for (int i = 0; i < 3; i++)
                {
                    xs[i] = mx + ux * along[i] + s * sideOff * nx;
                    zs[i] = mz + uz * along[i] + s * sideOff * nz;
                }
                float? frac = RoadFraction(xs, zs, 3);
                if (frac.HasValue && frac.Value < NativeDriverConfig.RoadOkFraction)
                    return false;
            }
            return true;
        }

        private bool GapIsRoad(Dash a, Dash b, int n)
        {
            float dxImg = b.x - a.x;
            float dyImg = b.y - a.y;
            if (Math.Sqrt(dxImg * dxImg + dyImg * dyImg) / n < 8.0)
                return true;

            float vx = b.X - a.X;
            float vz = b.Z - a.Z;
            float len = (float)Math.Sqrt(vx * vx + vz * vz);
            if (len < 1e-6f) len = 1f;
            float nx = vz / len;
            float nz = -vx / len;
            float p = NativeDriverConfig.P;
            float[] lat = { -0.05f * p, 0f, 0.05f * p };
            int gCount = n * 3;
            float[] gxs = new float[gCount];
            float[] gzs = new float[gCount];
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                float t = (i + 0.5f) / n;
                for (int j = 0; j < 3; j++)
                {
                    gxs[k] = a.X + vx * t + nx * lat[j];
                    gzs[k] = a.Z + vz * t + nz * lat[j];
                    k++;
                }
            }
            float? frac = RoadFraction(gxs, gzs, gCount);
            if (frac.HasValue && frac.Value < NativeDriverConfig.RoadOkFraction)
                return false;

            int w = Cam.Width, h = Cam.Height, minY = Math.Max(0, (int)Cam.Yh + 2);
            _scratchA.Clear();
            for (int i = 0; i < gCount; i++)
            {
                Cam.ToImage(gxs[i], gzs[i], out float fx, out float fy);
                int xi = (int)Math.Round(fx);
                int yi = (int)Math.Round(fy);
                if (xi >= 0 && xi < w && yi >= minY && yi < h)
                    _scratchA.Add(_scoreS[yi * w + xi]);
            }

            float sideOff = NativeDriverConfig.GapSideOffset;
            _scratchB.Clear();
            for (int i = 0; i < n; i++)
            {
                float t = (i + 0.5f) / n;
                for (int s = -1; s <= 1; s += 2)
                {
                    float sx = a.X + vx * t + nx * (s * sideOff);
                    float sz = a.Z + vz * t + nz * (s * sideOff);
                    Cam.ToImage(sx, sz, out float fx, out float fy);
                    int xi = (int)Math.Round(fx);
                    int yi = (int)Math.Round(fy);
                    if (xi >= 0 && xi < w && yi >= minY && yi < h)
                        _scratchB.Add(_scoreS[yi * w + xi]);
                }
            }

            if (_scratchA.Count > 0 && _scratchB.Count > 0)
            {
                float gapMed = ColorLab.Median(_scratchA);
                float sideMed = ColorLab.Median(_scratchB);
                if (gapMed > NativeDriverConfig.GapRelMax * sideMed + NativeDriverConfig.AutoGapAbsMargin)
                    return false;
            }
            return true;
        }

        private List<Dash> FindCandidates(GroundCameraModel cam, List<RejectInfo> rejects)
        {
            int w = cam.Width;
            int h = cam.Height;
            int total = w * h;
            float rv = RoadV ?? NativeDriverConfig.AutoRoadScoreBase;
            float loThr = Math.Max(NativeDriverConfig.AutoLoThr, 1.40f * rv);
            float hiThr = Math.Max(NativeDriverConfig.AutoHiThr, 1.80f * rv);

            Array.Clear(_labels, 0, total);
            _blobMinX.Clear(); _blobMinY.Clear();
            _blobMaxX.Clear(); _blobMaxY.Clear();
            _blobArea.Clear();
            _blobSumX.Clear(); _blobSumY.Clear();
            _blobHasHi.Clear();

            // Index 0 unused sentinel
            _blobMinX.Add(0); _blobMinY.Add(0);
            _blobMaxX.Add(0); _blobMaxY.Add(0);
            _blobArea.Add(0);
            _blobSumX.Add(0); _blobSumY.Add(0);
            _blobHasHi.Add(false);

            int nextLabel = 0;
            for (int sy = 0; sy < h; sy++)
            {
                int rowOff = sy * w;
                for (int sx = 0; sx < w; sx++)
                {
                    int startIdx = rowOff + sx;
                    if (_labels[startIdx] != 0 || _scoreU8[startIdx] <= loThr)
                        continue;

                    nextLabel++;
                    int qHead = 0, qTail = 0;
                    _bfsQueue[qTail++] = startIdx;
                    _labels[startIdx] = nextLabel;

                    int minX = sx, maxX = sx, minY = sy, maxY = sy, area = 0;
                    double sumX = 0.0, sumY = 0.0;
                    bool hasHi = false;

                    while (qHead < qTail)
                    {
                        int cur = _bfsQueue[qHead++];
                        int cy = cur / w;
                        int cx = cur - cy * w;
                        area++;
                        sumX += cx;
                        sumY += cy;
                        if (_scoreU8[cur] > hiThr) hasHi = true;
                        if (cx < minX) minX = cx;
                        if (cx > maxX) maxX = cx;
                        if (cy < minY) minY = cy;
                        if (cy > maxY) maxY = cy;

                        int ny0 = cy > 0 ? cy - 1 : 0;
                        int ny1 = cy < h - 1 ? cy + 1 : h - 1;
                        int nx0 = cx > 0 ? cx - 1 : 0;
                        int nx1 = cx < w - 1 ? cx + 1 : w - 1;
                        for (int ny = ny0; ny <= ny1; ny++)
                        {
                            int nRow = ny * w;
                            for (int nx = nx0; nx <= nx1; nx++)
                            {
                                int ni = nRow + nx;
                                if (_labels[ni] == 0 && _scoreU8[ni] > loThr)
                                {
                                    _labels[ni] = nextLabel;
                                    _bfsQueue[qTail++] = ni;
                                }
                            }
                        }
                    }

                    _blobMinX.Add(minX); _blobMinY.Add(minY);
                    _blobMaxX.Add(maxX); _blobMaxY.Add(maxY);
                    _blobArea.Add(area);
                    _blobSumX.Add(sumX); _blobSumY.Add(sumY);
                    _blobHasHi.Add(hasHi);
                }
            }

            var dashes = new List<Dash>(16);
            float maxArea = 0.03f * w * h;
            float p = NativeDriverConfig.P;
            int dashId = 1;

            for (int lbl = 1; lbl <= nextLabel; lbl++)
            {
                int area = _blobArea[lbl];
                if (area < 6 || area > maxArea || !_blobHasHi[lbl])
                    continue;

                int bx = _blobMinX[lbl];
                int by = _blobMinY[lbl];
                int bw = _blobMaxX[lbl] - bx + 1;
                int bh = _blobMaxY[lbl] - by + 1;
                float centX = (float)(_blobSumX[lbl] / area);
                float centY = (float)(_blobSumY[lbl] / area);

                if (by < cam.Ymin) { rejects.Add(new RejectInfo(centX, centY, "range")); continue; }
                if (bw > 0.35f * w) { rejects.Add(new RejectInfo(centX, centY, "wide")); continue; }
                if (bx <= 0 || bx + bw >= w) { rejects.Add(new RejectInfo(centX, centY, "edge")); continue; }
                bool bottom = (by + bh) >= h - 1;

                int m = Math.Max(3, (int)(0.7f * Math.Min(bw, bh)));
                int x0 = Math.Max(0, bx - m);
                int y0 = Math.Max(0, by - m);
                int x1 = Math.Min(w, bx + bw + m);
                int y1 = Math.Min(h, by + bh + m);
                int sw = x1 - x0;
                int sh = y1 - y0;
                int subN = sw * sh;

                if (_dilateTmp.Length < subN) _dilateTmp = new byte[subN];
                if (_outerMask.Length < subN) _outerMask = new byte[subN];
                if (_rowPref.Length < Math.Max(sw, sh) + 1) _rowPref = new int[Math.Max(sw, sh) + 1];

                // Separable horizontal box dilation by radius m
                for (int sy = 0; sy < sh; sy++)
                {
                    int gyRow = (y0 + sy) * w + x0;
                    _rowPref[0] = 0;
                    for (int sx = 0; sx < sw; sx++)
                        _rowPref[sx + 1] = _rowPref[sx] + (_labels[gyRow + sx] == lbl ? 1 : 0);
                    int outRow = sy * sw;
                    for (int sx = 0; sx < sw; sx++)
                    {
                        int l = Math.Max(0, sx - m);
                        int r = Math.Min(sw - 1, sx + m);
                        _dilateTmp[outRow + sx] = (_rowPref[r + 1] - _rowPref[l]) > 0 ? (byte)1 : (byte)0;
                    }
                }
                // Separable vertical box dilation by radius m
                for (int sx = 0; sx < sw; sx++)
                {
                    _rowPref[0] = 0;
                    for (int sy = 0; sy < sh; sy++)
                        _rowPref[sy + 1] = _rowPref[sy] + _dilateTmp[sy * sw + sx];
                    for (int sy = 0; sy < sh; sy++)
                    {
                        int t = Math.Max(0, sy - m);
                        int bt = Math.Min(sh - 1, sy + m);
                        _outerMask[sy * sw + sx] = (_rowPref[bt + 1] - _rowPref[t]) > 0 ? (byte)1 : (byte)0;
                    }
                }

                _scratchA.Clear(); // blob values
                _scratchB.Clear(); // ring values
                for (int sy = 0; sy < sh; sy++)
                {
                    int gy = y0 + sy;
                    int subRow = sy * sw;
                    for (int sx = 0; sx < sw; sx++)
                    {
                        int gx = x0 + sx;
                        int gIdx = gy * w + gx;
                        if (_labels[gIdx] == lbl)
                        {
                            _scratchA.Add(_scoreU8[gIdx]);
                        }
                        else if (_outerMask[subRow + sx] != 0)
                        {
                            // Exclude 3x3 inner dilation
                            bool touchesInner = false;
                            int ny0 = gy > 0 ? gy - 1 : 0;
                            int ny1 = gy < h - 1 ? gy + 1 : h - 1;
                            int nx0 = gx > 0 ? gx - 1 : 0;
                            int nx1 = gx < w - 1 ? gx + 1 : w - 1;
                            for (int ny = ny0; ny <= ny1 && !touchesInner; ny++)
                            {
                                int nr = ny * w;
                                for (int nx = nx0; nx <= nx1; nx++)
                                {
                                    if (_labels[nr + nx] == lbl) { touchesInner = true; break; }
                                }
                            }
                            if (!touchesInner)
                                _scratchB.Add(_scoreU8[gIdx]);
                        }
                    }
                }

                if (_scratchB.Count < 8) { rejects.Add(new RejectInfo(centX, centY, "ring")); continue; }
                float blobV = ColorLab.Median(_scratchA);
                _scratchB.Sort();
                float ringMed = ColorLab.Percentile(_scratchB, 0.50f);
                float ringP85 = ColorLab.Percentile(_scratchB, 0.85f);
                float contrast = blobV / Math.Max(ringMed, 1f);
                if (contrast < NativeDriverConfig.MinContrast || ringP85 > 0.88f * blobV)
                {
                    rejects.Add(new RejectInfo(centX, centY, "contrast"));
                    continue;
                }

                // Project blob pixels to flat ground plane and compute 2x2 covariance
                _scratchA.Clear(); // gx
                _scratchB.Clear(); // gz
                double sumGx = 0.0, sumGz = 0.0;
                for (int sy = by; sy < by + bh; sy++)
                {
                    int rowOff = sy * w;
                    for (int sx = bx; sx < bx + bw; sx++)
                    {
                        if (_labels[rowOff + sx] != lbl) continue;
                        cam.ToGround(sx + 0.5f, sy + 0.5f, out float gx, out float gz);
                        _scratchA.Add(gx);
                        _scratchB.Add(gz);
                        sumGx += gx;
                        sumGz += gz;
                    }
                }

                int cnt = _scratchA.Count;
                float mx = (float)(sumGx / cnt);
                float mz = (float)(sumGz / cnt);
                if (mz > NativeDriverConfig.MaxRange) { rejects.Add(new RejectInfo(centX, centY, "range")); continue; }

                float ux = 0f, uz = 1f, elong = 0f, length = 0f, thick = 0f;
                if (cnt >= 12)
                {
                    double cxx = 0.0, cxz = 0.0, czz = 0.0;
                    for (int i = 0; i < cnt; i++)
                    {
                        double dx = _scratchA[i] - mx;
                        double dz = _scratchB[i] - mz;
                        cxx += dx * dx;
                        cxz += dx * dz;
                        czz += dz * dz;
                    }
                    double invN = 1.0 / (cnt - 1);
                    cxx *= invN; cxz *= invN; czz *= invN;

                    double mid = 0.5 * (cxx + czz);
                    double hd = 0.5 * (cxx - czz);
                    double rad = Math.Sqrt(hd * hd + cxz * cxz);
                    double lamBig = Math.Max(mid + rad, 1e-9);
                    double lamSmall = Math.Max(mid - rad, 1e-9);

                    length = (float)Math.Sqrt(12.0 * lamBig);
                    thick = (float)Math.Sqrt(12.0 * lamSmall);
                    elong = length / thick;

                    double ex, ez;
                    if (Math.Abs(cxz) > 1e-12)
                    {
                        ex = lamBig - czz;
                        ez = cxz;
                    }
                    else if (cxx >= czz)
                    {
                        ex = 1.0; ez = 0.0;
                    }
                    else
                    {
                        ex = 0.0; ez = 1.0;
                    }
                    double elen = Math.Sqrt(ex * ex + ez * ez);
                    ux = (float)(ex / Math.Max(elen, 1e-12));
                    uz = (float)(ez / Math.Max(elen, 1e-12));
                    if (uz < 0f) { ux = -ux; uz = -uz; }
                }

                if (!bottom)
                {
                    float denomZ = Math.Max(mz, 0.3f * p);
                    float expected = NativeDriverConfig.DashArea * cam.F * cam.F / (denomZ * denomZ * denomZ);
                    float minFrac = NativeDriverConfig.SizeMinFraction * (FlexDashes ? NativeDriverConfig.FlexSizeMinScale : 1f);
                    if (area < minFrac * expected) { rejects.Add(new RejectInfo(centX, centY, "small")); continue; }
                }

                float rowDepth = mz * mz / cam.F;
                float colWidth = mz / cam.F;
                float lenMin = NativeDriverConfig.DashLenMin * (FlexDashes ? NativeDriverConfig.FlexLenMinScale : 1f);
                float lenMax = NativeDriverConfig.DashLenMax * (FlexDashes ? NativeDriverConfig.FlexLenMaxScale : 1f);
                bool oriented = false;

                if (mz <= NativeDriverConfig.ShapeRange || area >= 25)
                {
                    if (area < 12) { rejects.Add(new RejectInfo(centX, centY, "tiny")); continue; }
                    if (length > lenMax * p + rowDepth) { rejects.Add(new RejectInfo(centX, centY, "long")); continue; }
                    if (thick > NativeDriverConfig.DashThickMax * p + 2f * colWidth) { rejects.Add(new RejectInfo(centX, centY, "thick")); continue; }
                    if (!bottom && length < lenMin * p) { rejects.Add(new RejectInfo(centX, centY, "short")); continue; }
                    if (elong < (bottom ? 1.15f : 1.5f)) { rejects.Add(new RejectInfo(centX, centY, "round")); continue; }
                    oriented = true;
                }
                else if (length > lenMax * p + 2f * rowDepth)
                {
                    rejects.Add(new RejectInfo(centX, centY, "long"));
                    continue;
                }

                if (!SidesAreRoad(mx, mz, oriented ? ux : 0f, oriented ? uz : 1f))
                {
                    rejects.Add(new RejectInfo(centX, centY, "sides"));
                    continue;
                }

                dashes.Add(new Dash
                {
                    Id = dashId++,
                    x = centX, y = centY,
                    bx = bx, by = by, w = bw, h = bh, area = area,
                    X = mx, Z = mz, ux = ux, uz = uz,
                    elong = elong, contrast = contrast,
                    clipped = bottom, bottom = bottom, oriented = oriented,
                    length = length, reachable = true
                });
            }

            return dashes;
        }

        // ------------------------------------------------------------------ chaining
        private struct LinkOption
        {
            public float cost;
            public Dash cand;
            public float ux, uz, dist, turn;
            public int n;
        }

        private sealed class ChainState
        {
            public List<Dash> chain;
            public HashSet<int> used;
            public float period;
            public bool hasPrevDir;
            public float prevDirX, prevDirZ;
            public float prevTurn;
            public float totalTurn;
            public float cost;

            public float Value => chain.Count - 0.7f * cost;
        }

        private float SeedScore(Dash d)
        {
            float p = NativeDriverConfig.P;
            float score = -0.35f * d.Z / p - 0.6f * Math.Abs(d.X) / p;
            if (PrevPath != null)
                score -= 1.2f * GroundGeometry.DistToPolyline(d.X, d.Z, PrevPath) / p;
            score += 0.4f * Math.Min(d.contrast, 3.0f) / 3.0f;
            if (d.bottom) score -= 0.1f;
            return score;
        }

        private List<LinkOption> FindLinks(ChainState st, List<Dash> dashes)
        {
            Dash cur = st.chain[st.chain.Count - 1];
            float period = st.period;
            float p = NativeDriverConfig.P;
            float linkMax = NativeDriverConfig.LinkMaxDeg * GroundGeometry.Deg2Rad;
            float dashAxisMax = NativeDriverConfig.DashAxisMaxDeg * GroundGeometry.Deg2Rad;
            float zigzagRad = NativeDriverConfig.ZigzagDeg * GroundGeometry.Deg2Rad;
            float chainTurnMax = NativeDriverConfig.ChainTurnMaxDeg * GroundGeometry.Deg2Rad;

            var outList = new List<LinkOption>(8);
            for (int i = 0; i < dashes.Count; i++)
            {
                Dash cand = dashes[i];
                if (st.used.Contains(cand.Id)) continue;
                float vx = cand.X - cur.X;
                float vz = cand.Z - cur.Z;
                float dist = (float)Math.Sqrt(vx * vx + vz * vz);
                if (dist < 1e-6f) continue;

                int n;
                float stepScale;
                if (FlexDashes)
                {
                    if (dist < NativeDriverConfig.FlexDistMin * p || dist > NativeDriverConfig.FlexDistMax * p)
                        continue;
                    n = Math.Max(1, Math.Min(4, (int)Math.Round(dist / p)));
                    stepScale = Math.Max(1f, dist / p);
                }
                else
                {
                    n = Math.Max(1, (int)Math.Round(dist / period));
                    if (n > 2) continue;
                    float coarse = 1f + 0.15f * Math.Max(cand.Z / p - 2f, 0f);
                    float tol = st.hasPrevDir ? NativeDriverConfig.LinkTol : NativeDriverConfig.FirstLinkTol;
                    if (Math.Abs(dist - n * period) > tol * period * coarse) continue;
                    stepScale = n;
                }

                float ux = vx / dist;
                float uz = vz / dist;
                float turn, bend, angCost;
                if (!st.hasPrevDir)
                {
                    bend = GroundGeometry.SignedAngle(0f, 1f, ux, uz);
                    float firstMax = bend * TurnHint > 0f ? NativeDriverConfig.FirstLinkTurnDeg : NativeDriverConfig.FirstLinkMaxDeg;
                    if (Math.Abs(bend) > firstMax * GroundGeometry.Deg2Rad) continue;
                    turn = 0f;
                    angCost = 0.35f * Math.Abs(bend);
                }
                else
                {
                    turn = GroundGeometry.SignedAngle(st.prevDirX, st.prevDirZ, ux, uz);
                    bend = turn;
                    if (Math.Abs(turn) > linkMax * stepScale) continue;
                    if (Math.Abs(st.totalTurn + turn) > chainTurnMax) continue;
                    if (st.prevTurn * turn < 0f && Math.Min(Math.Abs(st.prevTurn), Math.Abs(turn)) > zigzagRad) continue;
                    angCost = Math.Abs(turn) / stepScale;
                }

                float mis = 0f;
                bool ok = true;
                for (int dIdx = 0; dIdx < 2; dIdx++)
                {
                    Dash dd = dIdx == 0 ? cur : cand;
                    if (dd.oriented)
                    {
                        float dot = Math.Min(1f, Math.Abs(ux * dd.ux + uz * dd.uz));
                        float ang = (float)Math.Acos(dot);
                        if (ang > dashAxisMax) { ok = false; break; }
                        mis += ang;
                    }
                    else if (Math.Abs(bend) > 20f * GroundGeometry.Deg2Rad)
                    {
                        ok = false; break;
                    }
                }
                if (!ok) continue;

                long key = (((long)cur.Id) << 32) | (((long)cand.Id) << 4) | (uint)n;
                if (!_gapCache.TryGetValue(key, out bool gapOk))
                {
                    gapOk = GapIsRoad(cur, cand, n);
                    _gapCache[key] = gapOk;
                }
                if (!gapOk) continue;

                float distCost = FlexDashes
                    ? 0.15f * (dist / p)
                    : 0.8f * Math.Abs(dist - n * period) / period + 0.4f * (n - 1);

                outList.Add(new LinkOption
                {
                    cost = distCost + angCost + 0.5f * mis,
                    cand = cand,
                    ux = ux, uz = uz, dist = dist, n = n, turn = turn
                });
            }

            outList.Sort((a, b) => a.cost.CompareTo(b.cost));
            return outList;
        }

        private static ChainState Extend(ChainState st, LinkOption link)
        {
            float p = NativeDriverConfig.P;
            float period = NativeDriverConfig.Clamp(0.6f * st.period + 0.4f * link.dist / link.n, 0.7f * p, 1.4f * p);
            float totalTurn = st.totalTurn;
            float prevTurn = st.prevTurn;
            if (st.hasPrevDir)
            {
                totalTurn += link.turn;
                prevTurn = link.turn;
            }
            var chain = new List<Dash>(st.chain.Count + 1);
            chain.AddRange(st.chain);
            chain.Add(link.cand);
            var used = new HashSet<int>(st.used) { link.cand.Id };
            return new ChainState
            {
                chain = chain,
                used = used,
                period = period,
                hasPrevDir = true,
                prevDirX = link.ux,
                prevDirZ = link.uz,
                prevTurn = prevTurn,
                totalTurn = totalTurn,
                cost = st.cost + link.cost
            };
        }

        private ChainState Grow(Dash seed, List<Dash> dashes)
        {
            var start = new ChainState
            {
                chain = new List<Dash> { seed },
                used = new HashSet<int> { seed.Id },
                period = NativeDriverConfig.P,
                hasPrevDir = false,
                prevTurn = 0f,
                totalTurn = 0f,
                cost = 0f
            };
            ChainState best = start;
            var beam = new List<ChainState> { start };

            while (beam.Count > 0 && beam[0].chain.Count < NativeDriverConfig.MaxChain)
            {
                var grown = new List<ChainState>(beam.Count * NativeDriverConfig.ChainBranch);
                for (int i = 0; i < beam.Count; i++)
                {
                    List<LinkOption> links = FindLinks(beam[i], dashes);
                    int take = Math.Min(NativeDriverConfig.ChainBranch, links.Count);
                    for (int j = 0; j < take; j++)
                        grown.Add(Extend(beam[i], links[j]));
                }
                if (grown.Count == 0) break;
                grown.Sort((a, b) => b.Value.CompareTo(a.Value));
                int keep = Math.Min(NativeDriverConfig.ChainBeam, grown.Count);
                beam.Clear();
                for (int i = 0; i < keep; i++) beam.Add(grown[i]);
                if (beam[0].Value > best.Value) best = beam[0];
            }
            return best;
        }

        private List<Dash> BuildChain(List<Dash> dashes)
        {
            _gapCache.Clear();
            float p = NativeDriverConfig.P;
            var seeds = new List<Dash>(dashes.Count);
            for (int i = 0; i < dashes.Count; i++)
            {
                Dash d = dashes[i];
                if (d.Z <= NativeDriverConfig.SeedRange && d.oriented && d.reachable)
                    seeds.Add(d);
            }
            if (PrevPath != null)
            {
                float gate = NativeDriverConfig.PrevPathGate + 0.25f * p * _prevPathAge;
                var nearPrev = new List<Dash>(seeds.Count);
                for (int i = 0; i < seeds.Count; i++)
                {
                    if (GroundGeometry.DistToPolyline(seeds[i].X, seeds[i].Z, PrevPath) <= gate)
                        nearPrev.Add(seeds[i]);
                }
                if (nearPrev.Count > 0 || _prevPathAge <= 2)
                    seeds = nearPrev;
            }
            seeds.Sort((a, b) => SeedScore(b).CompareTo(SeedScore(a)));
            int maxSeeds = Math.Min(6, seeds.Count);

            List<Dash> bestChain = new List<Dash>();
            float bestValue = -1e9f;
            for (int i = 0; i < maxSeeds; i++)
            {
                Dash seed = seeds[i];
                ChainState st = Grow(seed, dashes);
                float value = st.chain.Count - 0.7f * st.cost + SeedScore(seed);
                if (TurnHint != 0f && st.chain.Count >= 2)
                {
                    float dx = st.chain[st.chain.Count - 1].X - st.chain[0].X;
                    float dz = st.chain[st.chain.Count - 1].Z - st.chain[0].Z;
                    float len = (float)Math.Sqrt(dx * dx + dz * dz);
                    float lead = dx / (len > 1e-6f ? len : 1f);
                    value += NativeDriverConfig.TurnHintWeight * lead * TurnHint;
                }
                if (value > bestValue)
                {
                    bestValue = value;
                    bestChain = st.chain;
                }
            }

            if (bestChain.Count == 1)
            {
                Dash d = bestChain[0];
                if (PrevPath == null || GroundGeometry.DistToPolyline(d.X, d.Z, PrevPath) > 0.6f * p)
                    return new List<Dash>();
            }
            return bestChain;
        }

        // ------------------------------------------------------------------ pursuit
        private static bool FindCorner(List<Dash> chain, out float direction, out float dist, out float bend, out float radius)
        {
            direction = 0f; dist = 0f; bend = 0f; radius = float.PositiveInfinity;
            if (chain.Count < 3) return false;

            int segN = chain.Count - 1;
            var segLen = new float[segN];
            var heads = new float[segN];
            for (int i = 0; i < segN; i++)
            {
                float dx = chain[i + 1].X - chain[i].X;
                float dz = chain[i + 1].Z - chain[i].Z;
                segLen[i] = (float)Math.Sqrt(dx * dx + dz * dz);
                heads[i] = (float)Math.Atan2(dx, dz);
            }
            var local = new float[segN - 1];
            for (int i = 0; i < segN - 1; i++)
                local[i] = GroundGeometry.WrapPi(heads[i + 1] - heads[i]);

            float total = GroundGeometry.WrapPi(heads[segN - 1] - heads[0]);
            if (Math.Abs(total) < NativeDriverConfig.HugStartDeg * GroundGeometry.Deg2Rad)
                return false;

            float totalSign = total >= 0f ? 1f : -1f;
            float sharpRad = NativeDriverConfig.CornerLocalDeg * GroundGeometry.Deg2Rad;
            int k = -1;
            for (int i = 0; i < local.Length; i++)
            {
                if (Math.Abs(local[i]) >= sharpRad && local[i] * totalSign > 0f)
                {
                    k = i;
                    break;
                }
            }
            if (k < 0)
            {
                float bestScore = -1e9f;
                for (int i = 0; i < local.Length; i++)
                {
                    float sc = Math.Abs(local[i]) * (local[i] * totalSign > 0f ? 1f : (local[i] == 0f ? 0f : -1f));
                    if (sc > bestScore) { bestScore = sc; k = i; }
                }
            }

            float d0 = (float)Math.Sqrt(chain[0].X * chain[0].X + chain[0].Z * chain[0].Z);
            dist = d0;
            for (int i = 0; i <= k; i++) dist += segLen[i];

            float angle = 0f, arc = 0f;
            for (int i = k; i < local.Length; i++)
            {
                if (local[i] * totalSign > 0f)
                {
                    angle += Math.Abs(local[i]);
                    arc += 0.5f * (segLen[i] + segLen[i + 1]);
                }
            }
            radius = angle > 1e-6f ? arc / angle : float.PositiveInfinity;
            direction = totalSign;
            bend = Math.Abs(total);
            return true;
        }

        private void UpdateHug(List<Dash> chain)
        {
            float want;
            if (!FindCorner(chain, out float direction, out float dist, out float bend, out float radius))
            {
                if (chain.Count == 2) return;
                want = 0f;
                _hugPhase = "";
            }
            else
            {
                float startRad = NativeDriverConfig.HugStartDeg * GroundGeometry.Deg2Rad;
                float span = (NativeDriverConfig.HugFullDeg - NativeDriverConfig.HugStartDeg) * GroundGeometry.Deg2Rad;
                float mag = NativeDriverConfig.Clamp((bend - startRad) / Math.Max(span, 1e-6f), 0f, 1f);
                if (LineMode == LineMode.Off)
                {
                    want = 0f;
                    _hugPhase = "";
                }
                else if (dist > NativeDriverConfig.TurnInDist)
                {
                    if (LineMode == LineMode.Racing)
                    {
                        want = -direction * NativeDriverConfig.HugOutside * mag;
                        _hugPhase = "out";
                    }
                    else
                    {
                        want = 0f;
                        _hugPhase = "wait";
                    }
                }
                else
                {
                    float inside = Math.Min(NativeDriverConfig.HugInside, Math.Max(0f, radius - NativeDriverConfig.HugMinRadius));
                    want = direction * inside * mag;
                    _hugPhase = "in";
                }
            }
            bool switching = want * _hug < 0f || Math.Abs(want) > Math.Abs(_hug);
            float rate = switching ? NativeDriverConfig.HugAttack : NativeDriverConfig.HugRelease;
            _hug += rate * (want - _hug);
        }

        private void ComputePursuit(
            List<Dash> chain,
            out List<Vec2f> poly,
            out bool hasTarget,
            out Vec2f target,
            out float curvature,
            out float turnAhead)
        {
            float p = NativeDriverConfig.P;
            poly = new List<Vec2f>();
            hasTarget = false;
            target = new Vec2f(0f, 0f);
            curvature = 0f;
            turnAhead = 0f;
            _lead = 0f;

            if (chain.Count >= 2)
            {
                float dx = chain[chain.Count - 1].X - chain[0].X;
                float dz = chain[chain.Count - 1].Z - chain[0].Z;
                float len = (float)Math.Sqrt(dx * dx + dz * dz);
                _lead = dx / (len > 1e-6f ? len : 1f);
            }
            else if (chain.Count == 1 && chain[0].oriented)
            {
                _lead = chain[0].ux;
            }

            if (chain.Count >= 3)
            {
                float v0x = chain[1].X - chain[0].X;
                float v0z = chain[1].Z - chain[0].Z;
                float v1x = chain[chain.Count - 1].X - chain[chain.Count - 2].X;
                float v1z = chain[chain.Count - 1].Z - chain[chain.Count - 2].Z;
                turnAhead = GroundGeometry.WrapPi((float)(Math.Atan2(v1x, v1z) - Math.Atan2(v0x, v0z)));
            }

            UpdateHug(chain);
            if (chain.Count == 0) return;

            for (int i = 0; i < chain.Count; i++)
                poly.Add(new Vec2f(chain[i].X, chain[i].Z));

            if (poly.Count == 1)
            {
                Dash d = chain[0];
                float ux = d.oriented ? d.ux : 0f;
                float uz = d.oriented ? d.uz : 1f;
                if (uz < 0.15f && Math.Abs(ux) < 0.15f) { ux = 0f; uz = 1f; }
                poly.Add(new Vec2f(d.X + ux * p, d.Z + uz * p));
            }

            Vec2f seg = poly[1] - poly[0];
            float segLen = Math.Max(seg.Length(), 1e-6f);
            Vec2f dir = new Vec2f(seg.x / segLen, seg.y / segLen);
            if (dir.y > 0.2f && poly[0].y > 0.9f * p)
            {
                float back = Math.Min((poly[0].y - 0.8f * p) / dir.y, 0.85f * p);
                poly.Insert(0, new Vec2f(poly[0].x - dir.x * back, poly[0].y - dir.y * back));
            }

            if (_hugPhase == "" && chain.Count >= 2 && Math.Abs(turnAhead) < NativeDriverConfig.HugStartDeg * GroundGeometry.Deg2Rad)
            {
                // Linear fit X = m*Z + b -> intercept at Z=0
                double sumZ = 0, sumX = 0, sumZZ = 0, sumZX = 0;
                int n = chain.Count;
                for (int i = 0; i < n; i++)
                {
                    double z = chain[i].Z;
                    double x = chain[i].X;
                    sumZ += z; sumX += x; sumZZ += z * z; sumZX += z * x;
                }
                double denom = n * sumZZ - sumZ * sumZ;
                double atCar = Math.Abs(denom) > 1e-9 ? (sumX * sumZZ - sumZ * sumZX) / denom : sumX / n;
                float baseFree = NativeDriverConfig.Clamp((float)(-atCar), -NativeDriverConfig.StraightTolerance, NativeDriverConfig.StraightTolerance);
                float pullFrac = NativeDriverConfig.Clamp(CenterAdjustPct, 0f, 100f) / 100f;
                float want = baseFree * (1f - pullFrac);
                _free += NativeDriverConfig.StraightFollow * (want - _free);
            }
            else
            {
                _free += NativeDriverConfig.HugRelease * (0f - _free);
            }

            float offset = _hug + _free;
            if (Math.Abs(offset) > 1e-3f)
                poly = GroundGeometry.OffsetPolyline(poly, offset);

            float look = NativeDriverConfig.Lookahead;
            target = poly[poly.Count - 1];
            float r0 = poly[0].Length();
            if (r0 >= look)
            {
                target = GroundGeometry.PointAlong(poly, GroundGeometry.NearestArcLength(poly) + NativeDriverConfig.JoinAhead);
            }
            else
            {
                for (int i = 0; i < poly.Count - 1; i++)
                {
                    float ri = poly[i].Length();
                    float rNext = poly[i + 1].Length();
                    if (ri < look && look <= rNext)
                    {
                        Vec2f a = poly[i];
                        Vec2f d = poly[i + 1] - a;
                        float qa = d.x * d.x + d.y * d.y;
                        float qb = 2f * (a.x * d.x + a.y * d.y);
                        float qc = (a.x * a.x + a.y * a.y) - look * look;
                        float disc = Math.Max(qb * qb - 4f * qa * qc, 0f);
                        float t = qa > 1e-9f ? (-qb + (float)Math.Sqrt(disc)) / (2f * qa) : 0f;
                        t = NativeDriverConfig.Clamp(t, 0f, 1f);
                        target = a + d * t;
                        break;
                    }
                }
            }

            hasTarget = true;
            float denomC = Math.Max(target.x * target.x + target.y * target.y, (0.5f * p) * (0.5f * p));
            curvature = 2f * target.x / denomC;
        }
    }

    /// <summary>
    /// Pre-drive scanner that learns road &amp; neutral dash colours (bright or dark) in CIE Lab.
    /// Native C# port of MatColorScanner from perception_auto.py.
    /// </summary>
    public sealed class MatColorScanner
    {
        private struct Vote
        {
            public string Polarity;
            public LabColor Road;
            public LabColor Dash;
            public float Horizon;
        }

        private readonly int _confirmFrames;
        private readonly int _window;
        private readonly AdaptiveDashFinder _brightProbe = new AdaptiveDashFinder();
        private readonly AdaptiveDashFinder _darkProbe = new AdaptiveDashFinder();
        private readonly Queue<Vote> _votes = new Queue<Vote>();

        public ColorProfile Profile { get; private set; }
        public float BestHorizon { get; private set; } = NativeDriverConfig.HorizonFraction;
        public bool Locked => Profile != null;

        public MatColorScanner(
            int confirmFrames = NativeDriverConfig.AutoScanConfirmFrames,
            int window = NativeDriverConfig.AutoScanWindow)
        {
            _confirmFrames = Math.Max(1, confirmFrames);
            _window = Math.Max(_confirmFrames, window);
        }

        public void SetFlexDashes(bool enabled)
        {
            _brightProbe.FlexDashes = enabled;
            _darkProbe.FlexDashes = enabled;
        }

        public void Reset()
        {
            _votes.Clear();
            Profile = null;
            BestHorizon = NativeDriverConfig.HorizonFraction;
            _brightProbe.ClearProfile();
            _darkProbe.ClearProfile();
        }

        public static LabColor EstimateRoadLab(byte[] workRgb, int w, int h, GroundCameraModel cam)
        {
            int row = cam != null
                ? Math.Max(0, (int)(cam.FullHeight * 0.70f - cam.CropTop))
                : (int)(h * 0.55f);
            row = Math.Min(row, Math.Max(0, h - 8));
            int x0 = (int)(w * 0.20f);
            int x1 = Math.Max(x0 + 4, (int)(w * 0.80f));

            var ls = new List<float>();
            var as_ = new List<float>();
            var bs = new List<float>();
            for (int y = row; y < h; y += 2)
            {
                int off = y * w;
                for (int x = x0; x < x1; x += 2)
                {
                    int p = (off + x) * 3;
                    ColorLab.RgbToOpenCvLab(workRgb[p], workRgb[p + 1], workRgb[p + 2], out float L, out float a, out float b);
                    ls.Add(L); as_.Add(a); bs.Add(b);
                }
            }
            if (ls.Count == 0) return new LabColor(60f, 128f, 128f);

            var lCopy = new List<float>(ls);
            var aCopy = new List<float>(as_);
            var bCopy = new List<float>(bs);
            var med = new LabColor(ColorLab.Median(lCopy), ColorLab.Median(aCopy), ColorLab.Median(bCopy));

            var il = new List<float>(ls.Count);
            var ia = new List<float>(ls.Count);
            var ib = new List<float>(ls.Count);
            for (int i = 0; i < ls.Count; i++)
            {
                var pt = new LabColor(ls[i], as_[i], bs[i]);
                if (LabColor.Distance(pt, med) < 35f)
                {
                    il.Add(ls[i]); ia.Add(as_[i]); ib.Add(bs[i]);
                }
            }
            if (il.Count >= 30)
                return new LabColor(ColorLab.Median(il), ColorLab.Median(ia), ColorLab.Median(ib));
            return med;
        }

        private static bool TryMeasureChainDashLab(AdaptiveDashFinder finder, List<Dash> chain, out LabColor result)
        {
            result = default;
            if (chain.Count == 0) return false;
            int w = finder.BufferWidth;
            int h = finder.BufferHeight;
            var sL = new List<float>();
            var sA = new List<float>();
            var sB = new List<float>();
            var roiScores = new List<float>();

            for (int ci = 0; ci < chain.Count; ci++)
            {
                Dash d = chain[ci];
                int rx = Math.Max(2, d.w / 2 + 1);
                int ry = Math.Max(2, d.h / 2 + 1);
                int x0 = Math.Max(0, (int)Math.Round(d.x) - rx);
                int x1 = Math.Min(w, (int)Math.Round(d.x) + rx + 1);
                int y0 = Math.Max(0, (int)Math.Round(d.y) - ry);
                int y1 = Math.Min(h, (int)Math.Round(d.y) + ry + 1);
                if (x1 <= x0 || y1 <= y0) continue;

                roiScores.Clear();
                for (int y = y0; y < y1; y++)
                {
                    int off = y * w;
                    for (int x = x0; x < x1; x++)
                        roiScores.Add(finder.ScoreS[off + x]);
                }
                roiScores.Sort();
                float thr = Math.Max(NativeDriverConfig.AutoLoThr, ColorLab.Percentile(roiScores, 0.60f));

                int hiCnt = 0;
                for (int y = y0; y < y1; y++)
                {
                    int off = y * w;
                    for (int x = x0; x < x1; x++)
                    {
                        if (finder.ScoreS[off + x] >= thr) hiCnt++;
                    }
                }
                if (hiCnt < 3) continue;

                for (int y = y0; y < y1; y++)
                {
                    int off = y * w;
                    for (int x = x0; x < x1; x++)
                    {
                        int idx = off + x;
                        if (finder.ScoreS[idx] >= thr)
                        {
                            sL.Add(finder.LabL[idx]);
                            sA.Add(finder.LabA[idx]);
                            sB.Add(finder.LabB[idx]);
                        }
                    }
                }
            }
            if (sL.Count == 0) return false;
            result = new LabColor(ColorLab.Median(sL), ColorLab.Median(sA), ColorLab.Median(sB));
            return true;
        }

        public ScanResult Step(byte[] workRgb, int width, int height, float fullHeight, float cropTop, bool wantMask = false)
        {
            var cam = new GroundCameraModel(width, height, BestHorizon, fullHeight, cropTop);
            LabColor roadLab = EstimateRoadLab(workRgb, width, height, cam);
            float roadL = roadLab.L;

            var cands = new List<string>(2);
            if (roadL < 210f) cands.Add("bright");
            if (roadL > 45f) cands.Add("dark");
            if (cands.Count == 0) { cands.Add("bright"); cands.Add("dark"); }

            PerceptionResult fallbackPerc = null;
            string topPol = null;
            float topScore = -1e9f;
            float runnerScore = -1e9f;
            PerceptionResult topPerc = null;
            LabColor topDash = default;
            float topHorizon = BestHorizon;

            for (int i = 0; i < cands.Count; i++)
            {
                string pol = cands[i];
                var initDash = pol == "bright" ? new LabColor(235f, 128f, 128f) : new LabColor(25f, 128f, 128f);
                AdaptiveDashFinder probe = pol == "bright" ? _brightProbe : _darkProbe;
                probe.SetProfile(ColorLab.MakeProfile(pol, roadLab, initDash), allowDrift: false);
                PerceptionResult perc = probe.Find(workRgb, width, height, fullHeight, cropTop, wantMask);
                if (fallbackPerc == null || perc.ChainCount > fallbackPerc.ChainCount)
                    fallbackPerc = perc;
                if (perc.ChainCount < NativeDriverConfig.AutoScanMinChain)
                    continue;
                if (!TryMeasureChainDashLab(probe, perc.Chain, out LabColor measuredDash))
                    continue;
                float da = measuredDash.a - 128f;
                float db = measuredDash.b - 128f;
                if (Math.Sqrt(da * da + db * db) > NativeDriverConfig.AutoMaxDashChroma)
                    continue;
                float dL = measuredDash.L - roadL;
                if (pol == "bright" && dL < 25f) continue;
                if (pol == "dark" && dL > -25f) continue;
                if (LabColor.Distance(measuredDash, roadLab) < NativeDriverConfig.AutoMinColorSep)
                    continue;

                float score = probe.ChainQuality(perc.Chain) + 0.25f * Math.Min(perc.Contrast, 4f);
                if (score > topScore)
                {
                    runnerScore = topScore;
                    topScore = score;
                    topPol = pol;
                    topPerc = perc;
                    topDash = measuredDash;
                    topHorizon = probe.Horizon;
                }
                else if (score > runnerScore)
                {
                    runnerScore = score;
                }
            }

            string winnerPol = null;
            PerceptionResult bestPerc = fallbackPerc;
            if (topPol != null)
            {
                bestPerc = topPerc;
                if (topScore > runnerScore + 0.5f)
                {
                    winnerPol = topPol;
                    if (_votes.Count >= _window) _votes.Dequeue();
                    _votes.Enqueue(new Vote { Polarity = topPol, Road = roadLab, Dash = topDash, Horizon = topHorizon });
                }
            }

            int brightVotes = 0, darkVotes = 0;
            foreach (Vote v in _votes)
            {
                if (v.Polarity == "bright") brightVotes++;
                else darkVotes++;
            }
            string leadPol = brightVotes >= darkVotes ? "bright" : "dark";
            int leadCount = Math.Max(brightVotes, darkVotes);

            if (bestPerc == null)
            {
                bestPerc = new PerceptionResult
                {
                    WorkWidth = width, WorkHeight = height, Cam = cam
                };
            }

            if (leadCount >= _confirmFrames)
            {
                var rl = new List<float>(); var ra = new List<float>(); var rb = new List<float>();
                var dl = new List<float>(); var da = new List<float>(); var db = new List<float>();
                var hs = new List<float>();
                foreach (Vote v in _votes)
                {
                    if (v.Polarity != leadPol) continue;
                    rl.Add(v.Road.L); ra.Add(v.Road.a); rb.Add(v.Road.b);
                    dl.Add(v.Dash.L); da.Add(v.Dash.a); db.Add(v.Dash.b);
                    hs.Add(v.Horizon);
                }
                BestHorizon = ColorLab.Median(hs);
                Profile = ColorLab.MakeProfile(
                    leadPol,
                    new LabColor(ColorLab.Median(rl), ColorLab.Median(ra), ColorLab.Median(rb)),
                    new LabColor(ColorLab.Median(dl), ColorLab.Median(da), ColorLab.Median(db)));
                return new ScanResult
                {
                    LockedProfile = Profile,
                    PreviewPerc = bestPerc,
                    StatusText = $"LOCKED: {Profile.ShortLabel} ({leadCount}/{_confirmFrames})",
                    Progress = _confirmFrames,
                    Total = _confirmFrames,
                    LeadingPolarity = leadPol,
                    BestHorizon = BestHorizon
                };
            }

            string roadName = ColorLab.DescribeColorLab(roadLab);
            string status;
            if (winnerPol != null)
            {
                string dashLbl = leadPol == "bright" ? "WHITE" : "BLACK";
                status = $"Scanning: {dashLbl} on {roadName} ({leadCount}/{_confirmFrames})";
            }
            else
            {
                status = $"Scanning {roadName} road - align car with dashes ({leadCount}/{_confirmFrames})";
            }
            return new ScanResult
            {
                LockedProfile = null,
                PreviewPerc = bestPerc,
                StatusText = status,
                Progress = leadCount,
                Total = _confirmFrames,
                LeadingPolarity = leadCount > 0 ? leadPol : null,
                BestHorizon = BestHorizon
            };
        }
    }
}
