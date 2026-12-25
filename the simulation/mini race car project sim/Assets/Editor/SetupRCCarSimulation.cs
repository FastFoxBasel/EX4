using RCCar.Native;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>
/// Wires BlackBroncoRC in Assets/Scenes/simScene.unity to the hybrid Unity 6 RC car
/// simulation: Rigidbody + 4 WheelColliders (RCCarPhysicsController with Tab FPV/Sky
/// toggle), FpvCameraMjpegStreamer (127.0.0.1:23459), RCCarUdpReceiver (127.0.0.1:23458),
/// RCCarNativeDriver (supporting both PythonVideoBridge and NativeCSharp via 'M'), and
/// RCCarNativeHud, while preserving all 3D city buildings/streetlamps in the scene.
/// </summary>
[InitializeOnLoad]
public static class SetupRCCarSimulation
{
    private const string ScenePath = "Assets/Scenes/simScene.unity";
    private const string CarObjectName = "BlackBroncoRC";
    private const string SpawnPointName = "CarSpawnPoint";
    private const string PrefabPath = "Assets/RCCar/Prefabs/BlackBroncoRC.prefab";
    private const string AutoSetupSessionKey = "RCHybridSimSetup_Done_v3";

    private const float RoadTopY = 0.015f;
    private const float CarScale = 0.76f;

    // FPVCamera local transform relative to BlackBroncoRC (world H = 0.44m, clear of hood/chrome rails)
    private static readonly Vector3 FpvLocalPos = new Vector3(0f, 0.58f, 0.28f);
    private static readonly Vector3 FpvLocalEuler = new Vector3(-5f, 0f, 0f);
    private const float FpvFieldOfView = 76f;
    private const float FpvNearClip = 0.05f;

    static SetupRCCarSimulation()
    {
        EditorApplication.delayCall += TryAutoSetupIfNeeded;
    }

    private static void TryAutoSetupIfNeeded()
    {
        if (Application.isBatchMode)
            return;
        if (EditorApplication.isPlayingOrWillChangePlaymode)
            return;
        if (SessionState.GetBool(AutoSetupSessionKey, false))
            return;

        Scene active = SceneManager.GetActiveScene();
        if (active.path != ScenePath)
            return;

        GameObject car = GameObject.Find(CarObjectName);
        if (car == null)
            return;

        bool hasLegacy =
            car.GetComponent<RCCarSimController>() != null;
        bool missingNative =
            car.GetComponent<RCCarPhysicsController>() == null ||
            car.GetComponent<RCCarNativeDriver>() == null ||
            car.GetComponent<RCCarNativeHud>() == null;
        bool missingBridge =
            car.GetComponent<FpvCameraMjpegStreamer>() == null ||
            car.GetComponent<RCCarUdpReceiver>() == null ||
            (!missingNative && (
                car.GetComponent<RCCarNativeDriver>().mjpegStreamer == null ||
                car.GetComponent<RCCarNativeDriver>().udpReceiver == null));
        bool needsPhysicsUpgrade = !missingNative && (
            car.GetComponent<RCCarNativeDriver>().speedPerTick <= 0.095f ||
            car.GetComponent<RCCarPhysicsController>().maxForwardSpeed <= 3.55f ||
            car.GetComponent<RCCarPhysicsController>().maxMotorTorque <= 28.5f);

        if (!hasLegacy && !missingNative && !missingBridge && !needsPhysicsUpgrade)
            return;

        SessionState.SetBool(AutoSetupSessionKey, true);
        SetupInActiveScene(saveScene: true);
    }

    [MenuItem("Tools/RC Simulation/Setup Hybrid RC Car Simulation")]
    public static void SetupMenu()
    {
        if (SceneManager.GetActiveScene().path != ScenePath)
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                return;
            EditorSceneManager.OpenScene(ScenePath);
        }

        SetupInActiveScene(saveScene: true);
    }

    public static void BuildFromBatch()
    {
        EditorSceneManager.OpenScene(ScenePath);
        SetupInActiveScene(saveScene: true);
    }

    public static void SetupInActiveScene(bool saveScene)
    {
        PlayerSettings.runInBackground = true;

        GameObject car = GameObject.Find(CarObjectName);
        if (car == null)
        {
            GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
            if (prefab == null)
            {
                Debug.LogError($"[SetupRCCarSimulation] '{CarObjectName}' not found in scene and prefab missing at {PrefabPath}.");
                return;
            }
            car = PrefabUtility.InstantiatePrefab(prefab) as GameObject;
            if (car != null)
                car.name = CarObjectName;
        }

        if (car == null)
            return;

        // Remove only the legacy kinematic controller; keep/configure MJPEG streamer & UDP receiver
        RemoveIfPresent<RCCarSimController>(car);

        // Scale car so road half-width (1.40m) and dash period (0.764m) match config.py in camera-heights
        car.transform.localScale = new Vector3(CarScale, CarScale, CarScale);

        GameObject spawnMarker = GameObject.Find(SpawnPointName);
        if (spawnMarker != null)
        {
            car.transform.position = new Vector3(spawnMarker.transform.position.x, RoadTopY + 0.02f, spawnMarker.transform.position.z);
            car.transform.rotation = spawnMarker.transform.rotation;
        }
        else
        {
            Vector3 p = car.transform.position;
            car.transform.position = new Vector3(p.x, RoadTopY + 0.02f, p.z);
        }

        // Configure or create FPVCamera child
        Transform fpvTf = car.transform.Find("FPVCamera");
        Camera fpvCam = fpvTf != null ? fpvTf.GetComponent<Camera>() : car.GetComponentInChildren<Camera>(true);
        if (fpvCam == null)
        {
            GameObject fpvGo = new GameObject("FPVCamera");
            fpvGo.transform.SetParent(car.transform, false);
            fpvCam = fpvGo.AddComponent<Camera>();
            fpvGo.AddComponent<AudioListener>();
        }

        fpvCam.gameObject.name = "FPVCamera";
        fpvCam.gameObject.tag = "MainCamera";
        fpvCam.gameObject.SetActive(true);
        fpvCam.enabled = true;
        fpvCam.transform.localPosition = FpvLocalPos;
        fpvCam.transform.localRotation = Quaternion.Euler(FpvLocalEuler);
        fpvCam.fieldOfView = FpvFieldOfView;
        fpvCam.nearClipPlane = FpvNearClip;
        fpvCam.depth = 1;

        // Find overview Main Camera (even if disabled)
        Camera overviewCam = null;
        Camera[] allCams = Resources.FindObjectsOfTypeAll<Camera>();
        for (int i = 0; i < allCams.Length; i++)
        {
            Camera c = allCams[i];
            if (c != null && c != fpvCam && c.gameObject.scene.IsValid() && c.gameObject.name == "Main Camera")
            {
                overviewCam = c;
                break;
            }
        }

        // Ensure Rigidbody + 4 WheelColliders + RCCarPhysicsController
        Rigidbody rb = car.GetComponent<Rigidbody>();
        if (rb == null) rb = car.AddComponent<Rigidbody>();

        RCCarPhysicsController phys = car.GetComponent<RCCarPhysicsController>();
        if (phys == null) phys = car.AddComponent<RCCarPhysicsController>();
        phys.carRigidbody = rb;
        phys.fpvCamera = fpvCam;
        phys.overviewCamera = overviewCam;
        phys.chassisMass = 16f;
        phys.centerOfMassOffset = new Vector3(0f, 0.08f, 0.03f);
        phys.maxSteerAngleDeg = 28f;
        phys.steerServoSpeedDegPerSec = 260f;
        phys.maxForwardSpeed = 4.6f;     // (3.5 < x < 5.0)
        phys.maxReverseSpeed = 2.2f;
        phys.manualDriveSpeed = 3.6f;
        phys.maxMotorTorque = 38f;       // (28 < x < 45)
        phys.maxBrakeTorque = 58f;
        phys.speedGainKp = 24f;
        phys.springStrength = 1650f;
        phys.springDamper = 180f;
        phys.antiRollStiffness = 380f;
        phys.forwardFrictionStiffness = 1.9f;
        phys.sidewaysFrictionStiffness = 2.3f;
        phys.downforceCoeff = 1.2f;
        phys.AutoFindAndConfigure();

        // Attach & configure FPVCamera HTTP MJPEG streamer (streams live FPV even in Sky camera view)
        FpvCameraMjpegStreamer mjpeg = car.GetComponent<FpvCameraMjpegStreamer>();
        if (mjpeg == null) mjpeg = car.AddComponent<FpvCameraMjpegStreamer>();
        mjpeg.fpvCamera = fpvCam;
        mjpeg.listenPort = 23459;
        mjpeg.streamWidth = 960;
        mjpeg.streamHeight = 540;
        mjpeg.supersample = 1;
        mjpeg.targetFps = 30f;
        mjpeg.jpegQuality = 88;
        mjpeg.useAsyncReadback = true;
        mjpeg.flipVertical = false;
        mjpeg.forceAnisotropicFiltering = true;
        mjpeg.autoStart = true;

        // Attach & configure 16-byte UDP receiver on loopback
        RCCarUdpReceiver udp = car.GetComponent<RCCarUdpReceiver>();
        if (udp == null) udp = car.AddComponent<RCCarUdpReceiver>();
        udp.listenPort = 23458;
        udp.commandTimeoutSeconds = 0.40f;
        udp.loopbackOnly = true;

        // Ensure hybrid driver (defaults to PythonVideoBridge; press 'M' to switch to NativeCSharp)
        RCCarNativeDriver nativeDriver = car.GetComponent<RCCarNativeDriver>();
        if (nativeDriver == null) nativeDriver = car.AddComponent<RCCarNativeDriver>();
        nativeDriver.fpvCamera = fpvCam;
        nativeDriver.physicsController = phys;
        nativeDriver.mjpegStreamer = mjpeg;
        nativeDriver.udpReceiver = udp;
        nativeDriver.controlMode = DriverControlMode.PythonVideoBridge;
        nativeDriver.captureWidth = 640;
        nativeDriver.captureHeight = 360;
        nativeDriver.workWidth = NativeDriverConfig.WorkWidth;
        nativeDriver.useAsyncReadback = true;
        nativeDriver.flipVerticalInput = true;
        nativeDriver.renderOverlay = true;
        nativeDriver.speedPerTick = 0.145f; // (0.09 < x < 0.2)

        // Ensure in-Unity HUD, Full-Screen Vision Overlay, Wheel Telemetry & Minimap
        RCCarNativeHud hud = car.GetComponent<RCCarNativeHud>();
        if (hud == null) hud = car.AddComponent<RCCarNativeHud>();
        hud.driver = nativeDriver;
        hud.physicsController = phys;
        hud.showHud = true;
        hud.showFullScreenVisionOverlay = true;
        hud.showVisionPip = true;
        hud.showWheelTelemetry = true;

        if (overviewCam != null)
        {
            AudioListener ovListener = overviewCam.GetComponent<AudioListener>();
            if (ovListener != null && fpvCam.GetComponent<AudioListener>() != null)
                ovListener.enabled = false;
        }

        EditorUtility.SetDirty(car);
        EditorUtility.SetDirty(rb);
        EditorUtility.SetDirty(phys);
        EditorUtility.SetDirty(mjpeg);
        EditorUtility.SetDirty(udp);
        EditorUtility.SetDirty(nativeDriver);
        EditorUtility.SetDirty(hud);
        Selection.activeGameObject = car;

        Scene scene = SceneManager.GetActiveScene();
        EditorSceneManager.MarkSceneDirty(scene);
        AssetDatabase.SaveAssets();
        if (saveScene)
            EditorSceneManager.SaveScene(scene);

        Debug.Log($"[SetupRCCarSimulation] Configured HYBRID {CarObjectName} (mode=PythonVideoBridge, MJPEG 960x540@30fps on 127.0.0.1:23459, UDP 127.0.0.1:23458, Rigidbody+4 WheelColliders, FPVCamera world Y={fpvCam.transform.position.y:0.00}m, FOV={FpvFieldOfView}, pitch={FpvLocalEuler.x:0.0} deg) and saved {scene.name}.");
    }

    private static void RemoveIfPresent<T>(GameObject go) where T : Component
    {
        T comp = go.GetComponent<T>();
        if (comp != null)
            Object.DestroyImmediate(comp);
    }
}
