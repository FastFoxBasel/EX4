using System;
using System.Collections.Generic;

namespace RCCar.Native
{
    /// <summary>
    /// Native C# port of LapController from Assets/DrivepythoonCode/modular_driver/controller.py.
    /// Defaults match drive_auto.py (gain=224, turnBoost=4, speedShift=4, steadySpeed=true, backupSpeed=3).
    /// </summary>
    public sealed class NativeLapController
    {
        public bool Armed { get; private set; }
        public float Gain = NativeDriverConfig.DefaultGain;
        public int ManualTrim = NativeDriverConfig.DefaultTrim;
        public int SpeedShift = NativeDriverConfig.DefaultSpeedShift;
        public bool SteadySpeed = NativeDriverConfig.SteadySpeed;
        public bool AutoSpeed = NativeDriverConfig.AutoSpeed;
        public int AutoSpeedMin = NativeDriverConfig.AutoSpeedMinShift;
        public int AutoSpeedMax = NativeDriverConfig.AutoSpeedMaxShift;
        public float AutoSpeedLevel { get; private set; }
        public float TurnBoost = NativeDriverConfig.TurnBoost;
        public bool BackupEnabled = NativeDriverConfig.BackupEnabled;
        public int BackupSpeed = NativeDriverConfig.BackupSpeedLevel;
        public float GainFactor { get; private set; } = NativeDriverConfig.GainStraightFactor;
        public bool Tight { get; private set; }
        public float TurnTrim { get; private set; }
        public float AimBearing { get; private set; }

        private struct BackupPhase
        {
            public string Name;
            public float Duration;
            public int Throttle;
            public float Side;
        }

        private float _steer;
        private float _bend;
        private float _throttle = NativeDriverConfig.ThrottleStop;
        private double _lastSeen = -1e9;
        private float _lastTargetSide;
        private float _turnMemory;
        private float _commitDir;
        private double _commitSince;
        private int _commitOk;
        private bool _joining;
        private double? _lostSince;
        private float _memoryAtLoss;
        private float _lastBearing;

        private bool _inBackup;
        private float _backupDir;
        private double _backupStart;
        private BackupPhase[] _backupPhases;
        private int _backupCount;
        private double _backupEnd = -1e9;
        private double? _searchSince;
        private float _lockDir;

        public float LeftRange => Math.Min(NativeDriverConfig.SteerLockTicks, NativeDriverConfig.Center + ManualTrim);
        public float RightRange => Math.Min(NativeDriverConfig.SteerLockTicks, 255f - (NativeDriverConfig.Center + ManualTrim));

        public int SteerByte()
        {
            float straight = NativeDriverConfig.Center + ManualTrim;
            float frac = Math.Abs(_steer) / NativeDriverConfig.SteerLockTicks;
            if (Gain >= NativeDriverConfig.GainMax - 1e-6f && frac >= NativeDriverConfig.TurnTrimMin)
            {
                float mag = Math.Min(1f, (frac - NativeDriverConfig.TurnTrimMin) /
                    Math.Max(NativeDriverConfig.TurnTrimFull - NativeDriverConfig.TurnTrimMin, 1e-6f));
                TurnTrim = _steer >= 0f ? NativeDriverConfig.TurnTrimTicks * mag : -NativeDriverConfig.TurnTrimTicks * mag;
            }
            else
            {
                TurnTrim = 0f;
            }
            _steer = NativeDriverConfig.Clamp(_steer, -LeftRange, RightRange);
            int val = (int)Math.Round(straight + _steer + TurnTrim);
            val = NativeDriverConfig.ClampByte(val, (int)(straight - LeftRange), (int)(straight + RightRange));
            return NativeDriverConfig.ClampByte(val, 0, 255);
        }

        private float CurrentSteerNorm()
        {
            float rng = _steer > 0f ? RightRange : LeftRange;
            return rng > 1e-4f ? NativeDriverConfig.Clamp(_steer / rng, -1f, 1f) : 0f;
        }

        public void SetAutoSpeedBounds(int? minShift = null, int? maxShift = null)
        {
            int lo = minShift ?? AutoSpeedMin;
            int hi = maxShift ?? AutoSpeedMax;
            lo = NativeDriverConfig.ClampByte(lo, NativeDriverConfig.AutoSpeedShiftFloor, NativeDriverConfig.AutoSpeedShiftCeil);
            hi = NativeDriverConfig.ClampByte(hi, NativeDriverConfig.AutoSpeedShiftFloor, NativeDriverConfig.AutoSpeedShiftCeil);
            if (minShift.HasValue && !maxShift.HasValue) lo = Math.Min(lo, hi);
            else if (maxShift.HasValue && !minShift.HasValue) hi = Math.Max(hi, lo);
            else if (lo > hi) { int t = lo; lo = hi; hi = t; }
            AutoSpeedMin = lo;
            AutoSpeedMax = hi;
        }

        private void AutoSpeedThrottleBounds(out int minThr, out int maxThr)
        {
            minThr = Math.Max(NativeDriverConfig.ThrottleStop + 6, NativeDriverConfig.ThrottleStraight + AutoSpeedMin);
            maxThr = Math.Max(minThr, NativeDriverConfig.ThrottleStraight + AutoSpeedMax);
            minThr = NativeDriverConfig.ClampByte(minThr, NativeDriverConfig.ThrottleStop, 255);
            maxThr = NativeDriverConfig.ClampByte(maxThr, NativeDriverConfig.ThrottleStop, 255);
        }

        private float TurnFraction() => SteadySpeed ? 1f : NativeDriverConfig.TurnSpeedFraction;

        private float TurnBoostAmount()
        {
            float rng = _steer > 0f ? RightRange : LeftRange;
            return TurnBoost * Math.Min(1f, Math.Abs(_steer) / Math.Max(rng, 1f));
        }

        private float CreepThrottle()
        {
            if (AutoSpeed)
            {
                AutoSpeedLevel = 0f;
                AutoSpeedThrottleBounds(out int minThr, out _);
                return minThr + TurnBoostAmount();
            }
            float turnCreep = NativeDriverConfig.ThrottleStop
                + ((NativeDriverConfig.ThrottleStraight - NativeDriverConfig.ThrottleStop) + SpeedShift) * TurnFraction();
            return Math.Max(turnCreep, NativeDriverConfig.ThrottleStop + 6) + TurnBoostAmount();
        }

        public int ReverseThrottle()
        {
            return NativeDriverConfig.ThrottleStop - NativeDriverConfig.BackupSpeedStep * BackupSpeed;
        }

        public void Arm(double now)
        {
            Armed = true;
            _steer = 0f;
            _bend = 0f;
            AutoSpeedLevel = 0f;
            _turnMemory = 0f;
            _commitDir = 0f;
            _commitOk = 0;
            _joining = false;
            _lostSince = null;
            _throttle = NativeDriverConfig.ThrottleStop;
            _lastSeen = -1e9;
            _inBackup = false;
            _backupCount = 0;
            _backupEnd = -1e9;
            _searchSince = null;
            _lastTargetSide = 0f;
        }

        public void Disarm()
        {
            Armed = false;
            _steer = 0f;
            _throttle = NativeDriverConfig.ThrottleStop;
            _inBackup = false;
            _searchSince = null;
        }

        public float TurnHint(double now)
        {
            if (_commitDir != 0f && now - _commitSince <= NativeDriverConfig.CommitMaxSeconds)
                return _commitDir;
            if (Math.Abs(_turnMemory) >= NativeDriverConfig.CommitMin)
                return _turnMemory >= 0f ? 1f : -1f;
            return 0f;
        }

        public DriverCommand Update(PerceptionResult perc, double now)
        {
            if (!Armed || perc == null)
            {
                _inBackup = false;
                return Decide(perc, now);
            }

            if (_inBackup)
                return BackupStep(perc, now);

            DriverCommand cmd = Decide(perc, now);
            if (BackupEnabled && ShouldBackUp(cmd, now))
                cmd = StartBackup(perc, now);
            return cmd;
        }

        private bool ShouldBackUp(DriverCommand cmd, double now)
        {
            if (cmd.State != "SEARCH")
            {
                _searchSince = null;
                if (cmd.State == "TRACK") _backupCount = 0;
                return false;
            }
            if (!_searchSince.HasValue)
            {
                _searchSince = now;
                return false;
            }
            if (_backupCount >= NativeDriverConfig.BackupMaxRepeats)
                return false;

            bool stationaryRetry = _backupCount > 0 && _throttle <= NativeDriverConfig.ThrottleStop;
            double cooldown = stationaryRetry ? 0.55 : NativeDriverConfig.BackupCooldownSeconds;
            if (now - _searchSince.Value < NativeDriverConfig.BackupAfterSeconds || now - _backupEnd < cooldown)
                return false;

            float dir = TurnDirection();
            if (dir == 0f) dir = _lastTargetSide;
            _lockDir = dir;
            return true;
        }

        private DriverCommand StartBackup(PerceptionResult perc, double now)
        {
            float dir = _lockDir;
            _backupPhases = new[]
            {
                new BackupPhase { Name = "stop", Duration = NativeDriverConfig.BackupStopSeconds, Throttle = NativeDriverConfig.ThrottleStop, Side = -dir },
                new BackupPhase { Name = "reverse", Duration = NativeDriverConfig.BackupReverseSeconds, Throttle = ReverseThrottle(), Side = -dir },
                new BackupPhase { Name = "settle", Duration = NativeDriverConfig.BackupSettleSeconds, Throttle = NativeDriverConfig.ThrottleStop, Side = dir },
            };
            _backupCount++;
            _inBackup = true;
            _backupDir = dir;
            _backupStart = now;
            return BackupStep(perc, now);
        }

        private DriverCommand BackupStep(PerceptionResult perc, double now)
        {
            double t = now - _backupStart;
            for (int i = 0; i < _backupPhases.Length; i++)
            {
                BackupPhase ph = _backupPhases[i];
                if (t < ph.Duration)
                {
                    float want = ph.Side > 0f ? RightRange : (ph.Side < 0f ? -LeftRange : 0f);
                    _steer += NativeDriverConfig.Clamp(want - _steer, -NativeDriverConfig.SteerSlewPerFrame, NativeDriverConfig.SteerSlewPerFrame);
                    _throttle = NativeDriverConfig.ThrottleStop;
                    string turn = _backupDir > 0f ? "right" : (_backupDir < 0f ? "left" : "straight");
                    return new DriverCommand(
                        SteerByte(),
                        ph.Throttle,
                        CurrentSteerNorm(),
                        "BACKUP",
                        $"{ph.Name}: 3-pt turn {turn} (#{_backupCount}/{NativeDriverConfig.BackupMaxRepeats})");
                }
                t -= ph.Duration;
            }

            float dir = _backupDir;
            _inBackup = false;
            _backupEnd = now;
            _searchSince = null;
            if (dir != 0f)
            {
                _commitDir = dir;
                _commitSince = now;
                _turnMemory = dir;
                _lastTargetSide = dir;
            }
            _lastSeen = now;
            _throttle = NativeDriverConfig.ThrottleStop;
            return Decide(perc, now);
        }

        private static bool StrongRoadAhead(PerceptionResult perc)
        {
            return perc.ChainCount >= NativeDriverConfig.CommitOverrideChain
                && perc.HasTarget
                && !perc.PathBlocked
                && perc.Chain[0].Z <= 2.2f * NativeDriverConfig.P
                && Math.Abs(perc.TurnAhead) < 35f * GroundGeometry.Deg2Rad;
        }

        private DriverCommand Decide(PerceptionResult perc, double now)
        {
            if (!Armed)
                return new DriverCommand(NativeDriverConfig.Center, NativeDriverConfig.ThrottleStop, 0f, "DISARMED", "press A to arm");

            if (perc == null)
            {
                _steer *= 0.5f;
                _throttle = NativeDriverConfig.ThrottleStop;
                return new DriverCommand(NativeDriverConfig.Center, NativeDriverConfig.ThrottleStop, 0f, "NO FRAME", "waiting for camera frame");
            }

            bool strongRoad = StrongRoadAhead(perc);
            if (perc.ChainCount >= 2 && perc.HasTarget
                && (strongRoad || Allowed(perc.Curvature, now, null, NativeDriverConfig.CommitCounterCurv, perc.Lead, perc.PathBlocked))
                && ShortChainOk(perc)
                && !SwitchBlocked(perc))
            {
                _lostSince = null;
                float d = (_commitDir != 0f && now - _commitSince <= NativeDriverConfig.CommitMaxSeconds) ? _commitDir : 0f;
                _joining = d != 0f && !strongRoad
                    && perc.Curvature * d < -NativeDriverConfig.CommitCounterCurv
                    && perc.Lead * d >= -NativeDriverConfig.LeadTolerance;
                if (_commitDir != 0f)
                {
                    if (strongRoad && ((Math.Abs(perc.Curvature) < 0.18f && Math.Abs(perc.TurnAhead) < 15f * GroundGeometry.Deg2Rad)
                        || perc.Curvature * _commitDir < -NativeDriverConfig.CommitCounterCurv))
                    {
                        _commitDir = 0f;
                        _commitOk = 0;
                    }
                    else if (!_joining)
                    {
                        _commitOk++;
                        if (_commitOk >= NativeDriverConfig.CommitReleaseFrames)
                            _commitDir = 0f;
                    }
                }
                return Track(perc, now);
            }

            _commitOk = 0;
            if (!_lostSince.HasValue)
            {
                _lostSince = now;
                _memoryAtLoss = _turnMemory;
            }
            if (_commitDir == 0f
                && now - _lostSince.Value >= NativeDriverConfig.CommitAfterSeconds
                && Math.Abs(_memoryAtLoss) >= NativeDriverConfig.CommitMin)
            {
                _commitDir = _memoryAtLoss >= 0f ? 1f : -1f;
                _commitSince = now;
            }

            DriverCommand? rec = Recover(perc, now);
            if (rec.HasValue) return rec.Value;

            DriverCommand? seek = Seek(perc, now);
            if (seek.HasValue) return seek.Value;

            return Lost(now);
        }

        private bool SwitchBlocked(PerceptionResult perc)
        {
            if (!perc.PathBlocked || Math.Abs(_turnMemory) < NativeDriverConfig.TurnMemoryMin)
                return false;
            float sign = _turnMemory >= 0f ? 1f : -1f;
            return perc.Curvature * sign < -NativeDriverConfig.CommitCounterCurv;
        }

        private bool ShortChainOk(PerceptionResult perc)
        {
            if (perc.ChainCount > NativeDriverConfig.ShortChain || Math.Abs(_turnMemory) < NativeDriverConfig.CommitMin)
                return true;
            float dir = _turnMemory >= 0f ? 1f : -1f;
            if (perc.Lead * dir >= -NativeDriverConfig.LeadTolerance && !perc.PathBlocked)
                return true;
            return perc.Curvature * dir >= -NativeDriverConfig.CommitCounterCurvDash;
        }

        private bool Allowed(float curvature, double now, float? direction, float limit, float? lead, bool blocked)
        {
            float dir;
            if (direction.HasValue) dir = direction.Value;
            else if (_commitDir != 0f && now - _commitSince <= NativeDriverConfig.CommitMaxSeconds) dir = _commitDir;
            else return true;

            if (dir == 0f) return true;
            if (curvature * dir >= -limit) return true;
            return lead.HasValue && lead.Value * dir >= -NativeDriverConfig.LeadTolerance && !blocked;
        }

        private float SeekDirection(double now)
        {
            if (_commitDir != 0f && now - _commitSince <= NativeDriverConfig.CommitMaxSeconds)
                return _commitDir;
            if (_lostSince.HasValue && now - _lostSince.Value < NativeDriverConfig.CommitAfterSeconds
                && Math.Abs(_memoryAtLoss) >= NativeDriverConfig.CommitMin)
                return _memoryAtLoss >= 0f ? 1f : -1f;
            return 0f;
        }

        private float TurnDirection()
        {
            if (_commitDir != 0f) return _commitDir;
            if (Math.Abs(_turnMemory) >= NativeDriverConfig.TurnMemoryMin)
                return _turnMemory >= 0f ? 1f : -1f;
            return 0f;
        }

        private string CommitNote()
        {
            if (_commitDir == 0f) return "";
            return _commitDir > 0f ? " [finishing right]" : " [finishing left]";
        }

        private static bool IsSideways(List<Dash> near)
        {
            float lim = (float)Math.Sin(NativeDriverConfig.RecoverSidewaysDeg * GroundGeometry.Deg2Rad);
            if (near.Count == 2)
            {
                float vx = near[1].X - near[0].X;
                float vz = near[1].Z - near[0].Z;
                float len = (float)Math.Sqrt(vx * vx + vz * vz);
                if (len > 1e-6f && Math.Abs(vx) / len >= lim) return true;
            }
            for (int i = 0; i < near.Count; i++)
            {
                if (near[i].oriented && Math.Abs(near[i].ux) >= lim) return true;
            }
            return false;
        }

        private DriverCommand? Recover(PerceptionResult perc, double now)
        {
            var near = new List<Dash>(4);
            if (perc.ChainCount > 0)
            {
                if (perc.ChainCount > 2) return null;
                for (int i = 0; i < perc.Chain.Count; i++)
                {
                    if (perc.Chain[i].Z > NativeDriverConfig.RecoverRange) return null;
                    near.Add(perc.Chain[i]);
                }
            }
            else
            {
                for (int i = 0; i < perc.Dashes.Count; i++)
                {
                    if (perc.Dashes[i].Z <= NativeDriverConfig.RecoverRange)
                        near.Add(perc.Dashes[i]);
                }
                if (near.Count < 1 || near.Count > 2) return null;
            }

            float nearX = 0f, nearZ = 0f;
            for (int i = 0; i < near.Count; i++)
            {
                nearX += near[i].X;
                if (near[i].Z > nearZ) nearZ = near[i].Z;
            }
            nearX /= near.Count;

            for (int i = 0; i < perc.Dashes.Count; i++)
            {
                Dash d = perc.Dashes[i];
                if (d.Z > NativeDriverConfig.RecoverRange
                    && Math.Abs(d.X - nearX) <= NativeDriverConfig.RecoverCorridor
                    && d.Z - nearZ <= 3.0f * NativeDriverConfig.P)
                {
                    return null;
                }
            }

            if (!IsSideways(near)) return null;

            float dir = TurnDirection();
            string why = "sideways dashes, keep turning";
            if (dir == 0f)
            {
                if (Math.Abs(nearX) >= NativeDriverConfig.RecoverDeadband)
                {
                    dir = nearX >= 0f ? 1f : -1f;
                    why = "sideways dashes on side";
                }
                else
                {
                    dir = _lastTargetSide;
                    why = "sideways dashes, last side";
                }
            }
            if (dir == 0f) return null;

            float lockVal = dir > 0f ? RightRange : -LeftRange;
            _steer = NativeDriverConfig.RecoverLockFraction * lockVal;
            float creep = CreepThrottle();
            _throttle = creep > _throttle ? Math.Min(creep, _throttle + NativeDriverConfig.ThrottleRampPerFrame) : creep;
            _lastSeen = now;
            _lastTargetSide = dir;
            _turnMemory = dir;
            _memoryAtLoss = dir;

            int thr = NativeDriverConfig.ClampByte((int)Math.Round(_throttle), NativeDriverConfig.ThrottleStop, 255);
            return new DriverCommand(
                SteerByte(),
                thr,
                CurrentSteerNorm(),
                "RECOVER",
                $"full {(dir > 0f ? "right" : "left")}: {why} ({near.Count}){CommitNote()}");
        }

        private DriverCommand? Seek(PerceptionResult perc, double now)
        {
            float p = NativeDriverConfig.P;
            float minDen = (0.5f * p) * (0.5f * p);
            float dir = SeekDirection(now);
            List<Dash> src = perc.ChainCount == 1 ? perc.Chain : perc.Dashes;
            Dash best = null;
            float bestDist = float.PositiveInfinity;

            for (int i = 0; i < src.Count; i++)
            {
                Dash q = src[i];
                if (!q.reachable) continue;
                float curv = 2f * q.X / Math.Max(q.X * q.X + q.Z * q.Z, minDen);
                bool ok = Allowed(curv, now, dir, NativeDriverConfig.CommitCounterCurvDash, null, false)
                    || (q.oriented && dir != 0f && q.ux * dir >= NativeDriverConfig.LeadMinDash);
                if (!ok) continue;
                float dist = (float)Math.Sqrt(q.X * q.X + q.Z * q.Z);
                if (dist < bestDist)
                {
                    bestDist = dist;
                    best = q;
                }
            }
            if (best == null) return null;

            AimBearing = (float)Math.Atan2(best.X, Math.Max(best.Z, 0.1f));
            float curvature = 2f * best.X / Math.Max(best.X * best.X + best.Z * best.Z, minDen);
            if (dir != 0f)
            {
                _steer = dir > 0f ? RightRange : -LeftRange;
            }
            else
            {
                float desired = NativeDriverConfig.Clamp(Gain * NativeDriverConfig.GainTurnFactor * curvature, -LeftRange, RightRange);
                float targetSteer = _steer + NativeDriverConfig.SteerSmoothing * (desired - _steer);
                _steer += NativeDriverConfig.Clamp(targetSteer - _steer, -NativeDriverConfig.SteerSlewPerFrame, NativeDriverConfig.SteerSlewPerFrame);
            }

            float creep = CreepThrottle();
            _throttle = creep > _throttle ? Math.Min(creep, _throttle + NativeDriverConfig.ThrottleRampPerFrame) : creep;
            _lastSeen = now;
            if (Math.Abs(best.X) > 0.2f * p)
                _lastTargetSide = best.X >= 0f ? 1f : -1f;

            float frac = CurrentSteerNorm();
            _turnMemory += NativeDriverConfig.TurnMemoryRate * (frac - _turnMemory);
            string side = best.X > 0.2f * p ? "right" : (best.X < -0.2f * p ? "left" : "ahead");
            int thr = NativeDriverConfig.ClampByte((int)Math.Round(_throttle), NativeDriverConfig.ThrottleStop, 255);
            return new DriverCommand(
                SteerByte(),
                thr,
                frac,
                "SEEK",
                $"dash {side} ({bestDist / p:0.0}P){CommitNote()}");
        }

        private float AutoSpeedScore(PerceptionResult perc)
        {
            if (perc.PathBlocked || Tight || perc.ChainCount < 2) return 0f;

            float k = Math.Abs(perc.Curvature);
            float curvScore = NativeDriverConfig.Clamp(
                (NativeDriverConfig.AutoSpeedCurveCurv - k) / Math.Max(NativeDriverConfig.AutoSpeedCurveCurv - NativeDriverConfig.AutoSpeedStraightCurv, 1e-6f),
                0f, 1f);
            float turnDeg = Math.Abs(perc.TurnAhead) * GroundGeometry.Rad2Deg;
            float turnScore = NativeDriverConfig.Clamp(
                (NativeDriverConfig.AutoSpeedTurnHighDeg - turnDeg) / Math.Max(NativeDriverConfig.AutoSpeedTurnHighDeg - NativeDriverConfig.AutoSpeedTurnLowDeg, 1e-6f),
                0f, 1f);
            float steerFrac = Math.Abs(CurrentSteerNorm());
            float steerScore = NativeDriverConfig.Clamp((0.80f - steerFrac) / 0.65f, 0f, 1f);
            float straightScore = Math.Min(curvScore, Math.Min(turnScore, steerScore));

            float farZ = 0f;
            for (int i = 0; i < perc.Chain.Count; i++)
                if (perc.Chain[i].Z > farZ) farZ = perc.Chain[i].Z;
            float reachScore = NativeDriverConfig.Clamp(
                (farZ - NativeDriverConfig.AutoSpeedEndZ) / Math.Max(NativeDriverConfig.AutoSpeedOpenZ - NativeDriverConfig.AutoSpeedEndZ, 1e-6f),
                0f, 1f);
            float chainScore = NativeDriverConfig.Clamp((perc.ChainCount - 2f) / 2.5f, 0f, 1f);
            float runwayScore = Math.Min(reachScore, chainScore);

            float score = straightScore * runwayScore;
            if (perc.Contrast < 1.9f) score = Math.Min(score, 0.5f);
            return NativeDriverConfig.Clamp(score, 0f, 1f);
        }

        private static float SpeedScore(PerceptionResult perc)
        {
            float k = Math.Abs(perc.Curvature);
            float s = (NativeDriverConfig.SpeedSlowCurvature - k) /
                Math.Max(NativeDriverConfig.SpeedSlowCurvature - NativeDriverConfig.SpeedFastCurvature, 1e-6f);
            s = NativeDriverConfig.Clamp(s, 0f, 1f);
            if (Math.Abs(perc.TurnAhead) > 35f * GroundGeometry.Deg2Rad) s = 0f;
            else if (Math.Abs(perc.TurnAhead) > 20f * GroundGeometry.Deg2Rad) s = Math.Min(s, 0.4f);
            if (perc.ChainCount < 2) s = 0f;
            else if (perc.ChainCount == 2) s = Math.Min(s, 0.5f);
            if (perc.Contrast < 1.9f) s = Math.Min(s, 0.5f);
            return s;
        }

        private DriverCommand Track(PerceptionResult perc, double now)
        {
            float tx = perc.Target.x;
            float tz = perc.Target.y;
            _lastSeen = now;
            _lastBearing = (float)Math.Atan2(tx, Math.Max(tz, 0.1f));
            AimBearing = _lastBearing;
            if (Math.Abs(_lastBearing) > 12f * GroundGeometry.Deg2Rad)
                _lastTargetSide = _lastBearing >= 0f ? 1f : -1f;

            float bendTurn = Math.Abs(perc.TurnAhead) / (NativeDriverConfig.BendFullTurnDeg * GroundGeometry.Deg2Rad);
            float bendCurv = Math.Abs(perc.Curvature) / NativeDriverConfig.BendFullCurvature;
            float bend = NativeDriverConfig.Clamp(Math.Max(bendTurn, bendCurv), 0f, 1f);
            float rate = bend > _bend ? NativeDriverConfig.BendRise : NativeDriverConfig.BendFall;
            _bend += rate * (bend - _bend);
            GainFactor = NativeDriverConfig.GainStraightFactor + _bend * (NativeDriverConfig.GainTurnFactor - NativeDriverConfig.GainStraightFactor);

            float desired = Gain * GainFactor * perc.Curvature;
            bool sameWay = Math.Abs(perc.TurnAhead) < NativeDriverConfig.TightStraightIgnoreDeg * GroundGeometry.Deg2Rad
                || perc.TurnAhead * perc.Curvature > 0f;
            Tight = _bend >= NativeDriverConfig.TightBend && Math.Abs(perc.Curvature) >= NativeDriverConfig.TightMinCurv && sameWay;
            if (Tight)
                desired = perc.Curvature > 0f ? RightRange : -LeftRange;
            desired = NativeDriverConfig.Clamp(desired, -LeftRange, RightRange);

            float targetSteer = _steer + NativeDriverConfig.SteerSmoothing * (desired - _steer);
            _steer += NativeDriverConfig.Clamp(targetSteer - _steer, -NativeDriverConfig.SteerSlewPerFrame, NativeDriverConfig.SteerSlewPerFrame);

            float frac = CurrentSteerNorm();
            float sample = (Math.Abs(frac) >= NativeDriverConfig.CommitMin || Math.Abs(perc.Lead) < 0.3f)
                ? frac
                : NativeDriverConfig.Clamp(perc.Lead, -1f, 1f);
            if (!_joining)
                _turnMemory += NativeDriverConfig.TurnMemoryRate * (sample - _turnMemory);

            float s = SpeedScore(perc);
            float want;
            string speedNote;
            if (AutoSpeed)
            {
                float rawLevel = AutoSpeedScore(perc);
                float lvlRate = rawLevel > AutoSpeedLevel ? NativeDriverConfig.AutoSpeedRise : NativeDriverConfig.AutoSpeedFall;
                AutoSpeedLevel = NativeDriverConfig.Clamp(AutoSpeedLevel + lvlRate * (rawLevel - AutoSpeedLevel), 0f, 1f);
                AutoSpeedThrottleBounds(out int minThr, out int maxThr);
                want = Math.Min(minThr + (maxThr - minThr) * AutoSpeedLevel + TurnBoostAmount(), maxThr);
                speedNote = $"auto {AutoSpeedLevel:0.00}";
            }
            else
            {
                float straightDrive = (NativeDriverConfig.ThrottleStraight - NativeDriverConfig.ThrottleStop) + SpeedShift;
                float tf = TurnFraction();
                float turnFactor = tf + (1f - tf) * s;
                want = Math.Max(NativeDriverConfig.ThrottleStop + straightDrive * turnFactor, NativeDriverConfig.ThrottleStop + 6) + TurnBoostAmount();
                speedNote = $"spd {s:0.00}";
            }

            _throttle = want > _throttle ? Math.Min(want, _throttle + NativeDriverConfig.ThrottleRampPerFrame) : want;
            int steerByte = SteerByte();
            int thrByte = NativeDriverConfig.ClampByte((int)Math.Round(_throttle), NativeDriverConfig.ThrottleStop, 255);
            return new DriverCommand(
                steerByte,
                thrByte,
                CurrentSteerNorm(),
                "TRACK",
                $"{perc.ChainCount} dashes  k={perc.Curvature:+0.00;-0.00;0.00}  g=x{GainFactor:0.00}{(Tight ? " TIGHT" : "")}  {speedNote}");
        }

        private DriverCommand Lost(double now)
        {
            double lostFor = now - _lastSeen;
            float turnDir = TurnDirection();
            if (turnDir != 0f) _lastTargetSide = turnDir;

            float creep = CreepThrottle();
            if (_lastTargetSide != 0f)
            {
                _steer = _lastTargetSide > 0f ? RightRange : -LeftRange;
                _throttle = Math.Min(_throttle, creep);
                string side = _lastTargetSide > 0f ? "right" : "left";
                int thr = NativeDriverConfig.ClampByte((int)Math.Round(_throttle), NativeDriverConfig.ThrottleStop, 255);
                return new DriverCommand(
                    SteerByte(),
                    thr,
                    CurrentSteerNorm(),
                    "SEARCH",
                    $"full lock {side} ({lostFor:0.0}s){CommitNote()}");
            }

            if (lostFor <= NativeDriverConfig.CoastSeconds)
            {
                _throttle = Math.Min(_throttle, creep);
                int thr = NativeDriverConfig.ClampByte((int)Math.Round(_throttle), NativeDriverConfig.ThrottleStop, 255);
                return new DriverCommand(SteerByte(), thr, CurrentSteerNorm(), "COAST", $"line lost {lostFor:0.00}s");
            }

            _throttle = Math.Min(_throttle, creep);
            int thrSearch = NativeDriverConfig.ClampByte((int)Math.Round(_throttle), NativeDriverConfig.ThrottleStop, 255);
            return new DriverCommand(SteerByte(), thrSearch, CurrentSteerNorm(), "SEARCH", $"searching ({lostFor:0.0}s){CommitNote()}");
        }
    }
}
