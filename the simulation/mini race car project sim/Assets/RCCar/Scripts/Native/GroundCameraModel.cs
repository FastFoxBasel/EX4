using System;
using System.Collections.Generic;

namespace RCCar.Native
{
    /// <summary>
    /// Flat-ground pinhole camera model and pure ground-plane geometry helpers.
    /// Image coordinates are top-down (y=0 top, y=height-1 bottom), matching OpenCV.
    /// Ground coordinates: X right positive, Z forward positive, in camera-height units.
    /// Port of camera.py and geometry.py.
    /// </summary>
    public sealed class GroundCameraModel
    {
        public int Width { get; private set; }
        public int Height { get; private set; }
        public float FullHeight { get; private set; }
        public float CropTop { get; private set; }
        public float Cx { get; private set; }
        public float F { get; private set; }
        public float Horizon { get; private set; }
        public float Yh { get; private set; }
        public float Ymin { get; private set; }

        public GroundCameraModel(int width, int height, float horizon, float? fullHeight = null, float cropTop = 0f)
        {
            Width = width;
            Height = height;
            FullHeight = fullHeight ?? height;
            CropTop = cropTop;
            Cx = width * 0.5f;
            F = NativeDriverConfig.FocalFraction * width;
            SetHorizon(horizon);
        }

        public void SetHorizon(float fraction)
        {
            Horizon = fraction;
            Yh = fraction * FullHeight - CropTop;
            Ymin = Yh + F / NativeDriverConfig.MaxRange;
        }

        public bool Inside(float x, float y)
        {
            return x >= 0f && x <= Width - 1 && y >= Math.Max(0f, Ymin) && y <= Height - 1;
        }

        public void ToGround(float x, float y, out float X, out float Z)
        {
            float dy = Math.Max(y - Yh, 1.0f);
            X = (x - Cx) / dy;
            Z = F / dy;
        }

        public void ToImage(float X, float Z, out float x, out float y)
        {
            float dy = F / Math.Max(Z, 1e-3f);
            x = Cx + X * dy;
            y = Yh + dy;
        }

        public static float CropTopFraction(int width, int height, float extraTopFraction = 0f)
        {
            float workH = height * (float)NativeDriverConfig.WorkWidth / Math.Max(1f, width);
            float cropHorizon = Math.Max(
                NativeDriverConfig.HorizonMin,
                NativeDriverConfig.HorizonFraction - NativeDriverConfig.HorizonStep);
            float first = cropHorizon * workH
                + NativeDriverConfig.FocalFraction * NativeDriverConfig.WorkWidth / NativeDriverConfig.MaxRange
                - NativeDriverConfig.CropMarginPx;
            float baseFrac = first / Math.Max(1f, workH);
            return NativeDriverConfig.Clamp(baseFrac - extraTopFraction, 0f, 0.95f);
        }
    }

    public static class GroundGeometry
    {
        public const float Deg2Rad = (float)(Math.PI / 180.0);
        public const float Rad2Deg = (float)(180.0 / Math.PI);

        /// <summary>Signed angle from (ax, az) to (bx, bz) in the ground plane (+ = right).</summary>
        public static float SignedAngle(float ax, float az, float bx, float bz)
        {
            float dot = ax * bx + az * bz;
            float cross = bx * az - bz * ax;
            return (float)Math.Atan2(cross, dot);
        }

        /// <summary>Wrap angle in radians into (-pi, pi].</summary>
        public static float WrapPi(float angle)
        {
            double twoPi = 2.0 * Math.PI;
            double a = (angle + Math.PI) % twoPi;
            if (a < 0.0) a += twoPi;
            return (float)(a - Math.PI);
        }

        /// <summary>Return curve parallel to poly, shifted `off` to its right (negative = left).</summary>
        public static List<Vec2f> OffsetPolyline(List<Vec2f> poly, float off)
        {
            int n = poly.Count;
            var result = new List<Vec2f>(n);
            if (n < 2)
            {
                for (int i = 0; i < n; i++) result.Add(poly[i]);
                return result;
            }

            var seg = new Vec2f[n - 1];
            for (int i = 0; i < n - 1; i++)
            {
                float dx = poly[i + 1].x - poly[i].x;
                float dy = poly[i + 1].y - poly[i].y;
                float len = Math.Max((float)Math.Sqrt(dx * dx + dy * dy), 1e-9f);
                seg[i] = new Vec2f(dx / len, dy / len);
            }

            for (int i = 0; i < n; i++)
            {
                Vec2f tang;
                if (i == 0) tang = seg[0];
                else if (i == n - 1) tang = seg[n - 2];
                else tang = new Vec2f(seg[i - 1].x + seg[i].x, seg[i - 1].y + seg[i].y);

                float tlen = Math.Max((float)Math.Sqrt(tang.x * tang.x + tang.y * tang.y), 1e-9f);
                float tx = tang.x / tlen;
                float tz = tang.y / tlen;
                float rx = tz;
                float rz = -tx;
                result.Add(new Vec2f(poly[i].x + off * rx, poly[i].y + off * rz));
            }
            return result;
        }

        /// <summary>Arc length along poly of the point nearest the car origin (0, 0).</summary>
        public static float NearestArcLength(List<Vec2f> poly)
        {
            float bestD = float.PositiveInfinity;
            float bestS = 0f;
            float sAcc = 0f;
            for (int i = 0; i < poly.Count - 1; i++)
            {
                Vec2f a = poly[i];
                Vec2f b = poly[i + 1];
                float abx = b.x - a.x;
                float aby = b.y - a.y;
                float seg = (float)Math.Sqrt(abx * abx + aby * aby);
                float denom = Math.Max(seg * seg, 1e-9f);
                float t = NativeDriverConfig.Clamp(-(a.x * abx + a.y * aby) / denom, 0f, 1f);
                float px = a.x + abx * t;
                float py = a.y + aby * t;
                float d = (float)Math.Sqrt(px * px + py * py);
                if (d < bestD)
                {
                    bestD = d;
                    bestS = sAcc + t * seg;
                }
                sAcc += seg;
            }
            return bestS;
        }

        /// <summary>Point at arc length s along poly (clamped to its ends).</summary>
        public static Vec2f PointAlong(List<Vec2f> poly, float s)
        {
            if (poly.Count == 0) return new Vec2f(0f, 0f);
            for (int i = 0; i < poly.Count - 1; i++)
            {
                Vec2f a = poly[i];
                Vec2f b = poly[i + 1];
                float abx = b.x - a.x;
                float aby = b.y - a.y;
                float seg = (float)Math.Sqrt(abx * abx + aby * aby);
                if (s <= seg)
                {
                    float t = Math.Max(s, 0f) / Math.Max(seg, 1e-9f);
                    return new Vec2f(a.x + abx * t, a.y + aby * t);
                }
                s -= seg;
            }
            return poly[poly.Count - 1];
        }

        /// <summary>Minimum Euclidean distance from (px, pz) to poly.</summary>
        public static float DistToPolyline(float px, float pz, List<Vec2f> poly)
        {
            if (poly == null || poly.Count == 0) return 0f;
            if (poly.Count == 1)
            {
                float dx = px - poly[0].x;
                float dz = pz - poly[0].y;
                return (float)Math.Sqrt(dx * dx + dz * dz);
            }

            float minD2 = float.PositiveInfinity;
            for (int i = 0; i < poly.Count - 1; i++)
            {
                Vec2f a = poly[i];
                Vec2f b = poly[i + 1];
                float abx = b.x - a.x;
                float abz = b.y - a.y;
                float apx = px - a.x;
                float apz = pz - a.y;
                float denom = Math.Max(abx * abx + abz * abz, 1e-9f);
                float t = NativeDriverConfig.Clamp((apx * abx + apz * abz) / denom, 0f, 1f);
                float cx = a.x + abx * t - px;
                float cz = a.y + abz * t - pz;
                float d2 = cx * cx + cz * cz;
                if (d2 < minD2) minD2 = d2;
            }
            return (float)Math.Sqrt(minD2);
        }
    }
}
