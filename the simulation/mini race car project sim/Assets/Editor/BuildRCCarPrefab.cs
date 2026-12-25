using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>
/// Imports the procedural black 4x4 Bronco RC car OBJ models (no roof camera),
/// configures URP materials, assembles Assets/RCCar/Prefabs/BlackBroncoRC.prefab
/// with 4 independent axle-centered wheels, and places it at CarSpawnPoint in simScene.
/// </summary>
[InitializeOnLoad]
public static class BuildRCCarPrefab
{
    private const string ScenePath = "Assets/Scenes/simScene.unity";
    private const string ModelsDir = "Assets/RCCar/Models";
    private const string MaterialsDir = "Assets/RCCar/Materials";
    private const string PrefabsDir = "Assets/RCCar/Prefabs";

    private const string BodyObjPath = ModelsDir + "/BlackBroncoBody.obj";
    private const string WheelObjPath = ModelsDir + "/BlackBroncoWheel.obj";
    private const string PrefabPath = PrefabsDir + "/BlackBroncoRC.prefab";

    private const string AutoBuiltSessionKey = "RCBlackBronco_AutoBuilt";
    private const string CarObjectName = "BlackBroncoRC";
    private const string SpawnPointName = "CarSpawnPoint";

    private const float RoadTopY = 0.015f;
    private const float AxleY = 0.145f;
    private const float FrontZ = 0.390f;
    private const float RearZ = -0.370f;
    private const float TrackHalf = 0.265f;

    private static readonly string[] BodyMaterialNames = new[]
    {
        "BodyBlack",
        "RoofWhite",
        "GlassDark",
        "TrimMatteBlack",
        "ChromeSilver",
        "HeadlightGlow",
        "TaillightRed",
    };

    private static readonly string[] WheelMaterialNames = new[]
    {
        "TireRubber",
        "RimSilver",
        "TrimMatteBlack",
        "ChromeSilver",
    };

    static BuildRCCarPrefab()
    {
        EditorApplication.delayCall += TryAutoBuildIfNeeded;
    }

    private static void TryAutoBuildIfNeeded()
    {
        if (Application.isBatchMode)
            return;
        if (EditorApplication.isPlayingOrWillChangePlaymode)
            return;
        if (SessionState.GetBool(AutoBuiltSessionKey, false))
            return;

        Scene active = SceneManager.GetActiveScene();
        if (active.path != ScenePath)
            return;

        if (GameObject.Find(CarObjectName) != null)
            return;

        SessionState.SetBool(AutoBuiltSessionKey, true);
        BuildPrefabAndPlaceInScene(saveScene: true);
    }

    [MenuItem("Tools/RC Simulation/Create Black RC Car Model")]
    public static void BuildMenu()
    {
        if (SceneManager.GetActiveScene().path != ScenePath)
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                return;
            EditorSceneManager.OpenScene(ScenePath);
        }

        BuildPrefabAndPlaceInScene(saveScene: true);
    }

    public static void BuildFromBatch()
    {
        EditorSceneManager.OpenScene(ScenePath);
        BuildPrefabAndPlaceInScene(saveScene: true);
    }

    private static void EnsureFolder(string assetFolderPath)
    {
        if (AssetDatabase.IsValidFolder(assetFolderPath))
            return;

        string parent = Path.GetDirectoryName(assetFolderPath)?.Replace('\\', '/');
        string folderName = Path.GetFileName(assetFolderPath);
        if (!string.IsNullOrEmpty(parent) && !AssetDatabase.IsValidFolder(parent))
            EnsureFolder(parent);
        AssetDatabase.CreateFolder(parent, folderName);
    }

    private static Material GetOrCreateMaterial(
        string matName,
        Color baseColor,
        float metallic,
        float smoothness,
        bool emissive = false,
        Color emissionColor = default)
    {
        string path = $"{MaterialsDir}/{matName}.mat";
        Shader urpLit = Shader.Find("Universal Render Pipeline/Lit");
        Material mat = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (mat == null)
        {
            mat = new Material(urpLit);
            AssetDatabase.CreateAsset(mat, path);
        }
        else if (urpLit != null && mat.shader != urpLit)
        {
            mat.shader = urpLit;
        }

        if (mat.HasProperty("_BaseColor")) mat.SetColor("_BaseColor", baseColor);
        if (mat.HasProperty("_Color")) mat.SetColor("_Color", baseColor);
        if (mat.HasProperty("_Metallic")) mat.SetFloat("_Metallic", metallic);
        if (mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness", smoothness);

        if (emissive)
        {
            mat.EnableKeyword("_EMISSION");
            if (mat.HasProperty("_EmissionColor"))
                mat.SetColor("_EmissionColor", emissionColor);
        }
        else
        {
            mat.DisableKeyword("_EMISSION");
        }

        EditorUtility.SetDirty(mat);
        return mat;
    }

    private static Dictionary<string, Material> CreateOrUpdateMaterials()
    {
        EnsureFolder(MaterialsDir);

        Dictionary<string, Material> mats = new Dictionary<string, Material>
        {
            ["BodyBlack"] = GetOrCreateMaterial("BodyBlack", new Color(0.075f, 0.080f, 0.092f, 1f), 0.35f, 0.80f),
            ["RoofWhite"] = GetOrCreateMaterial("RoofWhite", new Color(0.91f, 0.92f, 0.93f, 1f), 0.05f, 0.45f),
            ["GlassDark"] = GetOrCreateMaterial("GlassDark", new Color(0.04f, 0.05f, 0.07f, 1f), 0.15f, 0.92f),
            ["TrimMatteBlack"] = GetOrCreateMaterial("TrimMatteBlack", new Color(0.11f, 0.115f, 0.125f, 1f), 0.0f, 0.22f),
            ["ChromeSilver"] = GetOrCreateMaterial("ChromeSilver", new Color(0.82f, 0.84f, 0.86f, 1f), 0.85f, 0.78f),
            ["HeadlightGlow"] = GetOrCreateMaterial("HeadlightGlow", new Color(0.96f, 0.98f, 1.0f, 1f), 0.0f, 0.90f, true, new Color(1.6f, 1.65f, 1.8f, 1f)),
            ["TaillightRed"] = GetOrCreateMaterial("TaillightRed", new Color(0.78f, 0.06f, 0.06f, 1f), 0.0f, 0.82f, true, new Color(0.65f, 0.04f, 0.04f, 1f)),
            ["TireRubber"] = GetOrCreateMaterial("TireRubber", new Color(0.13f, 0.135f, 0.145f, 1f), 0.0f, 0.16f),
            ["RimSilver"] = GetOrCreateMaterial("RimSilver", new Color(0.86f, 0.88f, 0.90f, 1f), 0.88f, 0.75f),
        };

        return mats;
    }

    private static void ConfigureModelImporter(string assetPath, string[] matNames, Dictionary<string, Material> mats)
    {
        ModelImporter importer = AssetImporter.GetAtPath(assetPath) as ModelImporter;
        if (importer == null)
        {
            Debug.LogWarning($"[BuildRCCarPrefab] ModelImporter not found for {assetPath}");
            return;
        }

        importer.globalScale = 1.0f;
        importer.importNormals = ModelImporterNormals.Calculate;
        importer.normalSmoothingAngle = 35.0f;
        importer.materialImportMode = ModelImporterMaterialImportMode.ImportViaMaterialDescription;

        for (int i = 0; i < matNames.Length; i++)
        {
            string mn = matNames[i];
            if (mats.TryGetValue(mn, out Material mat) && mat != null)
            {
                AssetImporter.SourceAssetIdentifier id = new AssetImporter.SourceAssetIdentifier(typeof(Material), mn);
                importer.AddRemap(id, mat);
            }
        }

        importer.SaveAndReimport();
    }

    private static void SyncRendererMaterials(GameObject root, Dictionary<string, Material> mats)
    {
        MeshRenderer[] renderers = root.GetComponentsInChildren<MeshRenderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            MeshRenderer mr = renderers[i];
            Material[] shared = mr.sharedMaterials;
            if (shared == null || shared.Length == 0)
                continue;

            bool changed = false;
            Material[] updated = new Material[shared.Length];
            for (int j = 0; j < shared.Length; j++)
            {
                updated[j] = shared[j];
                string matName = shared[j] != null ? shared[j].name : mr.gameObject.name;
                if (mats.TryGetValue(matName, out Material desired))
                {
                    if (updated[j] != desired)
                    {
                        updated[j] = desired;
                        changed = true;
                    }
                }
                else if (mats.TryGetValue(mr.gameObject.name, out Material byGoName))
                {
                    if (updated[j] != byGoName)
                    {
                        updated[j] = byGoName;
                        changed = true;
                    }
                }
            }

            if (changed)
                mr.sharedMaterials = updated;
        }
    }

    private static GameObject AddWheelInstance(
        Transform wheelsParent,
        GameObject wheelModel,
        string name,
        Vector3 localPos,
        Quaternion localRot,
        Dictionary<string, Material> mats)
    {
        GameObject pivot = new GameObject(name);
        pivot.transform.SetParent(wheelsParent, false);
        pivot.transform.localPosition = localPos;
        pivot.transform.localRotation = localRot;

        GameObject meshGo = Object.Instantiate(wheelModel, pivot.transform);
        meshGo.name = name + "_Mesh";
        meshGo.transform.localPosition = Vector3.zero;
        meshGo.transform.localRotation = Quaternion.identity;
        meshGo.transform.localScale = Vector3.one;
        SyncRendererMaterials(meshGo, mats);

        return pivot;
    }

    public static void BuildPrefabAndPlaceInScene(bool saveScene)
    {
        AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);

        EnsureFolder(PrefabsDir);
        Dictionary<string, Material> mats = CreateOrUpdateMaterials();

        ConfigureModelImporter(BodyObjPath, BodyMaterialNames, mats);
        ConfigureModelImporter(WheelObjPath, WheelMaterialNames, mats);

        GameObject bodyModel = AssetDatabase.LoadAssetAtPath<GameObject>(BodyObjPath);
        GameObject wheelModel = AssetDatabase.LoadAssetAtPath<GameObject>(WheelObjPath);
        if (bodyModel == null || wheelModel == null)
        {
            Debug.LogError($"[BuildRCCarPrefab] Missing OBJ assets. body={bodyModel != null}, wheel={wheelModel != null}");
            return;
        }

        // Assemble clean prefab hierarchy
        GameObject root = new GameObject(CarObjectName);

        GameObject bodyGo = Object.Instantiate(bodyModel, root.transform);
        bodyGo.name = "Body";
        bodyGo.transform.localPosition = Vector3.zero;
        bodyGo.transform.localRotation = Quaternion.identity;
        bodyGo.transform.localScale = Vector3.one;
        SyncRendererMaterials(bodyGo, mats);

        GameObject wheelsParent = new GameObject("Wheels");
        wheelsParent.transform.SetParent(root.transform, false);
        wheelsParent.transform.localPosition = Vector3.zero;
        wheelsParent.transform.localRotation = Quaternion.identity;

        Quaternion leftRot = Quaternion.Euler(0f, 180f, 0f);
        Quaternion rightRot = Quaternion.identity;

        AddWheelInstance(wheelsParent.transform, wheelModel, "Wheel_FL", new Vector3(-TrackHalf, AxleY, FrontZ), leftRot, mats);
        AddWheelInstance(wheelsParent.transform, wheelModel, "Wheel_FR", new Vector3( TrackHalf, AxleY, FrontZ), rightRot, mats);
        AddWheelInstance(wheelsParent.transform, wheelModel, "Wheel_RL", new Vector3(-TrackHalf, AxleY, RearZ),  leftRot, mats);
        AddWheelInstance(wheelsParent.transform, wheelModel, "Wheel_RR", new Vector3( TrackHalf, AxleY, RearZ),  rightRot, mats);

        GameObject colGo = new GameObject("BodyCollider");
        colGo.transform.SetParent(root.transform, false);
        BoxCollider box = colGo.AddComponent<BoxCollider>();
        box.center = new Vector3(0f, 0.34f, 0f);
        box.size = new Vector3(0.58f, 0.38f, 1.18f);

        GameObject prefab = PrefabUtility.SaveAsPrefabAsset(root, PrefabPath);
        Object.DestroyImmediate(root);

        // Place or replace instance in simScene at CarSpawnPoint (tires flush on road surface)
        GameObject oldInstance = GameObject.Find(CarObjectName);
        if (oldInstance != null)
            Object.DestroyImmediate(oldInstance);

        Vector3 spawnPos = new Vector3(7.20f, RoadTopY, -4.82f);
        Quaternion spawnRot = Quaternion.identity;
        GameObject spawnMarker = GameObject.Find(SpawnPointName);
        if (spawnMarker != null)
        {
            spawnPos = new Vector3(spawnMarker.transform.position.x, RoadTopY, spawnMarker.transform.position.z);
            spawnRot = spawnMarker.transform.rotation;
        }

        GameObject instance = PrefabUtility.InstantiatePrefab(prefab) as GameObject;
        if (instance != null)
        {
            instance.name = CarObjectName;
            instance.transform.position = spawnPos;
            instance.transform.rotation = spawnRot;
            Selection.activeGameObject = instance;
        }

        Scene scene = SceneManager.GetActiveScene();
        EditorSceneManager.MarkSceneDirty(scene);
        AssetDatabase.SaveAssets();
        if (saveScene)
            EditorSceneManager.SaveScene(scene);

        Debug.Log($"[BuildRCCarPrefab] Created {PrefabPath} and placed instance in {scene.name} at {spawnPos}");

        if (SceneView.lastActiveSceneView != null && instance != null)
        {
            Bounds focus = new Bounds(instance.transform.position + new Vector3(0f, 0.28f, 0f), new Vector3(1.8f, 1.0f, 2.2f));
            SceneView.lastActiveSceneView.Frame(focus, instant: true);
        }
    }
}
