using System;
using UnityEngine;
using UnityEngine.InputSystem;

namespace RCCar.Native
{
    public struct WheelTelemetry
    {
        public string Name;
        public bool Grounded;
        public float Rpm;
        public float MotorTorque;
        public float BrakeTorque;
        public float SteerAngleDeg;
        public float ForwardSlip;
        public float SidewaysSlip;
        public float SuspensionCompression;
        public float DownforceN;
    }

    /// <summary>
    /// Real Unity physics vehicle controller using Rigidbody + 4 WheelColliders (AWD).
    /// Tuned for high-speed stability (low CoM, true Ackermann steering, speed-squared downforce,
    /// overdamped springs, anti-roll bars, and WheelCollider substeps).
    /// Supports closed-loop target speed / steering commands from RCCarNativeDriver as well
    /// as manual WASD/Arrow override, collision tracking, R reset, and Tab camera switching.
    /// </summary>
    [RequireComponent(typeof(Rigidbody))]
    public class RCCarPhysicsController : MonoBehaviour
    {
        private const float WheelbaseLocal = 0.76f;   // 0.390f - (-0.370f)
        private const float TrackWidthLocal = 0.53f;  // 2 * 0.265f

        [Header("References")]
        public Rigidbody carRigidbody;
        public WheelCollider wcFL;
        public WheelCollider wcFR;
        public WheelCollider wcRL;
        public WheelCollider wcRR;
        public Transform wheelFL;
        public Transform wheelFR;
        public Transform wheelRL;
        public Transform wheelRR;
        public Camera fpvCamera;
        public Camera overviewCamera;

        [Header("Steering & Drive Tuning")]
        public float maxSteerAngleDeg = 28f;
        public float steerServoSpeedDegPerSec = 260f;
        public float maxForwardSpeed = 4.6f;     // (3.5 < x < 5.0)
        public float maxReverseSpeed = 2.2f;
        public float manualDriveSpeed = 3.6f;
        public float maxMotorTorque = 38f;       // (28 < x < 45) per wheel, AWD total = 152 N·m
        public float maxBrakeTorque = 58f;       // per wheel
        public float speedGainKp = 24f;          // torque per m/s error
        public float antiRollStiffness = 380f;
        public float downforceCoeff = 1.2f;      // F = coeff * v^2 (+25 N grip at 4.6 m/s)

        [Header("Suspension Defaults (auto-setup)")]
        public float chassisMass = 16f;          // 4.0 kg sprung mass per corner
        public Vector3 centerOfMassOffset = new Vector3(0f, 0.08f, 0.03f); // SSF ≈ 3.31g, slight fwd bias
        public float wheelColliderRadius = 0.145f;
        public float suspensionDistance = 0.08f;
        public float springStrength = 1650f;     // fn ≈ 3.23 Hz
        public float springDamper = 180f;        // ζ ≈ 1.10 (overdamped, bounce-free FPV)
        public float forwardFrictionStiffness = 1.9f;
        public float sidewaysFrictionStiffness = 2.3f;

        public float ForwardSpeed { get; private set; }
        public float TargetSpeed { get; private set; }
        public float CurrentSteerDeg { get; private set; }
        public float TargetSteerDeg { get; private set; }
        public float LateralAccel { get; private set; }
        public bool ManualOverrideActive { get; private set; }
        public int CollisionCount { get; private set; }
        public float LastImpactSpeed { get; private set; }
        public bool ShowingOverview { get; private set; }
        public WheelTelemetry[] WheelStates => _wheelStates;

        public event Action OnReset;

        private readonly WheelTelemetry[] _wheelStates = new WheelTelemetry[]
        {
            new WheelTelemetry { Name = "FL" },
            new WheelTelemetry { Name = "FR" },
            new WheelTelemetry { Name = "RL" },
            new WheelTelemetry { Name = "RR" }
        };

        private float _aiTargetSteerNorm;
        private float _aiTargetSpeed;
        private bool _aiHasCommand;
        private Vector3 _spawnPos;
        private Quaternion _spawnRot;
        private static readonly Quaternion LeftWheelFlip = Quaternion.Euler(0f, 180f, 0f);

        private void Awake()
        {
            Application.runInBackground = true;
            AutoFindAndConfigure();
            _spawnPos = transform.position;
            _spawnRot = transform.rotation;
            ApplyCameraView(showOverview: false);
        }

        public void AutoFindAndConfigure()
        {
            if (carRigidbody == null)
                carRigidbody = GetComponent<Rigidbody>();

            if (carRigidbody != null)
            {
                carRigidbody.mass = chassisMass;
                carRigidbody.linearDamping = 0.06f;
                carRigidbody.angularDamping = 0.8f;
                carRigidbody.interpolation = RigidbodyInterpolation.Interpolate;
                carRigidbody.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
                carRigidbody.centerOfMass = centerOfMassOffset;
            }

            if (fpvCamera == null)
                fpvCamera = GetComponentInChildren<Camera>(true);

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

            if (wheelFL == null) wheelFL = transform.Find("Wheels/Wheel_FL");
            if (wheelFR == null) wheelFR = transform.Find("Wheels/Wheel_FR");
            if (wheelRL == null) wheelRL = transform.Find("Wheels/Wheel_RL");
            if (wheelRR == null) wheelRR = transform.Find("Wheels/Wheel_RR");

            Transform wcParent = transform.Find("WheelColliders");
            if (wcParent == null)
            {
                GameObject wcGo = new GameObject("WheelColliders");
                wcGo.transform.SetParent(transform, false);
                wcParent = wcGo.transform;
            }

            if (wcFL == null) wcFL = GetOrCreateWheelCollider(wcParent, "WC_FL", new Vector3(-0.265f, 0.185f, 0.390f));
            if (wcFR == null) wcFR = GetOrCreateWheelCollider(wcParent, "WC_FR", new Vector3(0.265f, 0.185f, 0.390f));
            if (wcRL == null) wcRL = GetOrCreateWheelCollider(wcParent, "WC_RL", new Vector3(-0.265f, 0.185f, -0.370f));
            if (wcRR == null) wcRR = GetOrCreateWheelCollider(wcParent, "WC_RR", new Vector3(0.265f, 0.185f, -0.370f));

            ConfigureWheelCollider(wcFL);
            ConfigureWheelCollider(wcFR);
            ConfigureWheelCollider(wcRL);
            ConfigureWheelCollider(wcRR);
        }

        private WheelCollider GetOrCreateWheelCollider(Transform parent, string name, Vector3 localPos)
        {
            Transform existing = parent.Find(name);
            if (existing != null)
            {
                WheelCollider existingWc = existing.GetComponent<WheelCollider>();
                if (existingWc != null) return existingWc;
            }
            GameObject go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = localPos;
            go.transform.localRotation = Quaternion.identity;
            return go.AddComponent<WheelCollider>();
        }

        private void ConfigureWheelCollider(WheelCollider wc)
        {
            if (wc == null) return;
            wc.mass = 1.0f; // 4:1 sprung/unsprung mass ratio
            wc.radius = wheelColliderRadius;
            wc.wheelDampingRate = 0.25f;
            wc.suspensionDistance = suspensionDistance;
            wc.forceAppPointDistance = 0.05f;
            wc.center = Vector3.zero;
            wc.ConfigureVehicleSubsteps(5f, 12, 15);

            JointSpring spring = wc.suspensionSpring;
            spring.spring = springStrength;
            spring.damper = springDamper;
            spring.targetPosition = 0.5f;
            wc.suspensionSpring = spring;

            WheelFrictionCurve fwd = wc.forwardFriction;
            fwd.extremumSlip = 0.30f;
            fwd.extremumValue = 1.25f;
            fwd.asymptoteSlip = 0.75f;
            fwd.asymptoteValue = 0.85f;
            fwd.stiffness = forwardFrictionStiffness;
            wc.forwardFriction = fwd;

            WheelFrictionCurve side = wc.sidewaysFriction;
            side.extremumSlip = 0.22f;
            side.extremumValue = 1.35f;
            side.asymptoteSlip = 0.55f;
            side.asymptoteValue = 0.95f;
            side.stiffness = sidewaysFrictionStiffness;
            wc.sidewaysFriction = side;
        }

        public void SetAutonomousCommand(float steerNorm, float targetSpeed)
        {
            _aiTargetSteerNorm = Mathf.Clamp(steerNorm, -1f, 1f);
            _aiTargetSpeed = Mathf.Clamp(targetSpeed, -maxReverseSpeed, maxForwardSpeed);
            _aiHasCommand = true;
        }

        public void ClearAutonomousCommand()
        {
            _aiTargetSteerNorm = 0f;
            _aiTargetSpeed = 0f;
            _aiHasCommand = false;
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

            SyncAllVisualWheels();
        }

        private void FixedUpdate()
        {
            if (carRigidbody == null)
                return;

            float dt = Time.fixedDeltaTime;
            ForwardSpeed = Vector3.Dot(carRigidbody.linearVelocity, transform.forward);
            LateralAccel = ForwardSpeed * carRigidbody.angularVelocity.y;

            // Speed-squared aerodynamic downforce for high-speed cornering grip
            float totalDownforce = downforceCoeff * ForwardSpeed * ForwardSpeed;
            if (totalDownforce > 0.01f)
                carRigidbody.AddForce(-transform.up * totalDownforce, ForceMode.Force);

            float targetSteerNorm = 0f;
            float targetSpeed = 0f;
            bool manual = false;

            Keyboard kb = Keyboard.current;
            if (kb != null)
            {
                bool fwd = kb.wKey.isPressed || kb.upArrowKey.isPressed;
                bool back = kb.sKey.isPressed || kb.downArrowKey.isPressed;
                bool left = kb.aKey.isPressed || kb.leftArrowKey.isPressed;
                bool right = kb.dKey.isPressed || kb.rightArrowKey.isPressed;
                bool handbrake = kb.spaceKey.isPressed;

                if (fwd || back || left || right || handbrake)
                {
                    manual = true;
                    if (!handbrake)
                    {
                        if (fwd && !back) targetSpeed = manualDriveSpeed;
                        else if (back && !fwd) targetSpeed = -manualDriveSpeed * 0.7f;
                    }
                    if (right && !left) targetSteerNorm = 1f;
                    else if (left && !right) targetSteerNorm = -1f;
                }
            }

            if (!manual && _aiHasCommand)
            {
                targetSteerNorm = _aiTargetSteerNorm;
                targetSpeed = _aiTargetSpeed;
            }
            ManualOverrideActive = manual;
            TargetSpeed = targetSpeed;

            // True Ackermann front-wheel steering geometry
            float targetSteerDeg = targetSteerNorm * maxSteerAngleDeg;
            TargetSteerDeg = targetSteerDeg;
            CurrentSteerDeg = Mathf.MoveTowards(CurrentSteerDeg, targetSteerDeg, steerServoSpeedDegPerSec * dt);

            float flAngle = CurrentSteerDeg;
            float frAngle = CurrentSteerDeg;
            if (Mathf.Abs(CurrentSteerDeg) > 0.1f)
            {
                float absRad = Mathf.Abs(CurrentSteerDeg) * Mathf.Deg2Rad;
                float turnRadius = WheelbaseLocal / Mathf.Tan(absRad);
                float halfTrack = TrackWidthLocal * 0.5f;
                float innerDeg = Mathf.Atan(WheelbaseLocal / Mathf.Max(turnRadius - halfTrack, 0.2f)) * Mathf.Rad2Deg;
                float outerDeg = Mathf.Atan(WheelbaseLocal / (turnRadius + halfTrack)) * Mathf.Rad2Deg;
                if (CurrentSteerDeg > 0f)
                {
                    // Turning right: FR is inner, FL is outer
                    flAngle = outerDeg;
                    frAngle = innerDeg;
                }
                else
                {
                    // Turning left: FL is inner, FR is outer
                    flAngle = -innerDeg;
                    frAngle = -outerDeg;
                }
            }
            if (wcFL != null) wcFL.steerAngle = flAngle;
            if (wcFR != null) wcFR.steerAngle = frAngle;

            // Closed-loop AWD speed & brake control
            float motorTorque = 0f;
            float brakeTorque = 0f;
            float speedErr = targetSpeed - ForwardSpeed;
            bool stopping = Mathf.Abs(targetSpeed) < 0.05f;
            bool reversingDirection = !stopping && Mathf.Abs(ForwardSpeed) > 0.15f && Mathf.Sign(targetSpeed) != Mathf.Sign(ForwardSpeed);

            if (stopping)
            {
                brakeTorque = maxBrakeTorque;
            }
            else if (reversingDirection)
            {
                brakeTorque = maxBrakeTorque;
                motorTorque = Mathf.Clamp(speedErr * speedGainKp, -maxMotorTorque, maxMotorTorque) * 0.35f;
            }
            else
            {
                motorTorque = Mathf.Clamp(speedErr * speedGainKp, -maxMotorTorque, maxMotorTorque);
                if (Mathf.Abs(ForwardSpeed) > Mathf.Abs(targetSpeed) + 0.15f)
                    brakeTorque = Mathf.Clamp(Mathf.Abs(speedErr) * 14f, 0f, maxBrakeTorque * 0.6f);
            }

            ApplyWheelTorque(wcFL, motorTorque, brakeTorque);
            ApplyWheelTorque(wcFR, motorTorque, brakeTorque);
            ApplyWheelTorque(wcRL, motorTorque, brakeTorque);
            ApplyWheelTorque(wcRR, motorTorque, brakeTorque);

            ApplyAntiRoll(wcFL, wcFR);
            ApplyAntiRoll(wcRL, wcRR);

            float perWheelDownforce = totalDownforce * 0.25f;
            UpdateWheelTelemetry(0, wcFL, perWheelDownforce);
            UpdateWheelTelemetry(1, wcFR, perWheelDownforce);
            UpdateWheelTelemetry(2, wcRL, perWheelDownforce);
            UpdateWheelTelemetry(3, wcRR, perWheelDownforce);

            SyncAllVisualWheels();
        }

        private void UpdateWheelTelemetry(int index, WheelCollider wc, float downforceN)
        {
            if (wc == null)
                return;

            ref WheelTelemetry state = ref _wheelStates[index];
            state.Rpm = wc.rpm;
            state.MotorTorque = wc.motorTorque;
            state.BrakeTorque = wc.brakeTorque;
            state.SteerAngleDeg = wc.steerAngle;
            state.DownforceN = downforceN;

            if (wc.GetGroundHit(out WheelHit hit))
            {
                state.Grounded = true;
                state.ForwardSlip = hit.forwardSlip;
                state.SidewaysSlip = hit.sidewaysSlip;
                float rawComp = (-wc.transform.InverseTransformPoint(hit.point).y - wc.radius) / Mathf.Max(wc.suspensionDistance, 0.01f);
                state.SuspensionCompression = Mathf.Clamp01(rawComp);
            }
            else
            {
                state.Grounded = false;
                state.ForwardSlip = 0f;
                state.SidewaysSlip = 0f;
                state.SuspensionCompression = 0f;
            }
        }

        private static void ApplyWheelTorque(WheelCollider wc, float motor, float brake)
        {
            if (wc == null) return;
            wc.motorTorque = motor;
            wc.brakeTorque = brake;
        }

        private void ApplyAntiRoll(WheelCollider left, WheelCollider right)
        {
            if (left == null || right == null || carRigidbody == null)
                return;

            float travelL = 1f;
            float travelR = 1f;
            bool groundedL = left.GetGroundHit(out WheelHit hitL);
            if (groundedL)
                travelL = (-left.transform.InverseTransformPoint(hitL.point).y - left.radius) / Mathf.Max(left.suspensionDistance, 0.01f);

            bool groundedR = right.GetGroundHit(out WheelHit hitR);
            if (groundedR)
                travelR = (-right.transform.InverseTransformPoint(hitR.point).y - right.radius) / Mathf.Max(right.suspensionDistance, 0.01f);

            float antiRollForce = (travelL - travelR) * antiRollStiffness;
            if (groundedL)
                carRigidbody.AddForceAtPosition(left.transform.up * -antiRollForce, left.transform.position);
            if (groundedR)
                carRigidbody.AddForceAtPosition(right.transform.up * antiRollForce, right.transform.position);
        }

        private void SyncAllVisualWheels()
        {
            SyncVisualWheel(wcFL, wheelFL, flipLeft: true);
            SyncVisualWheel(wcFR, wheelFR, flipLeft: false);
            SyncVisualWheel(wcRL, wheelRL, flipLeft: true);
            SyncVisualWheel(wcRR, wheelRR, flipLeft: false);
        }

        private static void SyncVisualWheel(WheelCollider wc, Transform meshTf, bool flipLeft)
        {
            if (wc == null || meshTf == null) return;
            wc.GetWorldPose(out Vector3 pos, out Quaternion rot);
            meshTf.position = pos;
            meshTf.rotation = flipLeft ? rot * LeftWheelFlip : rot;
        }

        private void OnCollisionEnter(Collision collision)
        {
            CollisionCount++;
            LastImpactSpeed = collision.relativeVelocity.magnitude;
        }

        public void ResetToSpawn()
        {
            if (carRigidbody != null)
            {
                carRigidbody.linearVelocity = Vector3.zero;
                carRigidbody.angularVelocity = Vector3.zero;
                carRigidbody.position = _spawnPos + new Vector3(0f, 0.03f, 0f);
                carRigidbody.rotation = _spawnRot;
            }
            transform.position = _spawnPos + new Vector3(0f, 0.03f, 0f);
            transform.rotation = _spawnRot;

            CurrentSteerDeg = 0f;
            TargetSteerDeg = 0f;
            ForwardSpeed = 0f;
            TargetSpeed = 0f;
            LateralAccel = 0f;
            CollisionCount = 0;
            LastImpactSpeed = 0f;
            ClearAutonomousCommand();
            ApplyWheelTorque(wcFL, 0f, maxBrakeTorque);
            ApplyWheelTorque(wcFR, 0f, maxBrakeTorque);
            ApplyWheelTorque(wcRL, 0f, maxBrakeTorque);
            ApplyWheelTorque(wcRR, 0f, maxBrakeTorque);
            for (int i = 0; i < _wheelStates.Length; i++)
            {
                _wheelStates[i].Rpm = 0f;
                _wheelStates[i].MotorTorque = 0f;
                _wheelStates[i].BrakeTorque = maxBrakeTorque;
                _wheelStates[i].SteerAngleDeg = 0f;
                _wheelStates[i].ForwardSlip = 0f;
                _wheelStates[i].SidewaysSlip = 0f;
                _wheelStates[i].DownforceN = 0f;
            }
            OnReset?.Invoke();
        }

        public void ToggleCamera()
        {
            if (overviewCamera == null) return;
            ApplyCameraView(!ShowingOverview);
        }

        private void ApplyCameraView(bool showOverview)
        {
            if (overviewCamera == null)
            {
                ShowingOverview = false;
                if (fpvCamera != null)
                {
                    fpvCamera.gameObject.SetActive(true);
                    fpvCamera.enabled = true;
                }
                return;
            }

            ShowingOverview = showOverview;
            if (showOverview)
            {
                overviewCamera.gameObject.SetActive(true);
                overviewCamera.enabled = true;
                if (fpvCamera != null) fpvCamera.depth = 0;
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
    }
}
