using System.Collections.Generic;
using System.IO;
using EasyRoads3Dv3;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

/// <summary>
/// Builds a closed RC play mat race track in Assets/Scenes/simScene.unity
/// using EasyRoads3D v3 Free's native ERModularBase / ERModularRoad components
/// (the public ERRoadNetwork / ERRoad API is disabled in EasyRoads3D Free).
/// </summary>
[InitializeOnLoad]
public static class BuildPlayMatTrack
{
    private const string ScenePath = "Assets/Scenes/simScene.unity";
    private const string TexturesDir = "Assets/Track/Textures";
    private const string MaterialsDir = "Assets/Track/Materials";

    private const string RoadTexPath = TexturesDir + "/PlayMatRoad.png";
    private const string BaseTexPath = TexturesDir + "/PlayMatBase.png";
    private const string StartFinishTexPath = TexturesDir + "/PlayMatStartFinish.png";

    private const string RoadMatPath = MaterialsDir + "/PlayMatRoad.mat";
    private const string BaseMatPath = MaterialsDir + "/PlayMatBase.mat";
    private const string StartFinishMatPath = MaterialsDir + "/PlayMatStartFinish.mat";
    private const string FloorMatPath = MaterialsDir + "/PlayMatFloor.mat";

    private const string AsphaltPhysicsMatPath = "Assets/EasyRoads3D/Resources/Materials/roads/Asphalt Physics Material.physicMaterial";

    private const string AutoBuiltSessionKey = "RCPlayMatTrack_AutoBuilt";
    private const string EnvRootName = "PlayMatTrackEnvironment";
    private const string SpawnPointName = "CarSpawnPoint";
    private const string RoadNetworkName = "Road Network";
    private const string RoadObjectName = "PlayMatTrack";

    // Mat physical scale & road parameters (matching photo aspect H/W = 1.4616)
    private const float MatWidth = 20.0f;
    private const float MatAspect = 1.4616f;
    private const float MatLength = MatWidth * MatAspect; // 29.232 m
    private const float RoadWidth = 2.80f;                // 0.140 * MatWidth
    private const float FaceDistance = 0.40f;
    private const float UvTiling = 0.611f;                // 1 V-repeat = 5.0 * 0.611 = 3.055 m (4 dash periods of 0.764 m)
    private const float RoadY = 0.015f;

    private const float StartFinishU = 0.858f;
    private const float StartFinishV = 0.595f;

    // Exact 60 uniform arc-length centerline markers (CCW following chevron direction)
    private static readonly Vector2[] TrackMarkersUV = new Vector2[]
    {
        new Vector2(0.86000f, 0.82102f), // 0
        new Vector2(0.85911f, 0.76375f), // 1
        new Vector2(0.85823f, 0.70649f), // 2
        new Vector2(0.85734f, 0.64922f), // 3
        new Vector2(0.85646f, 0.59196f), // 4
        new Vector2(0.85557f, 0.53469f), // 5
        new Vector2(0.85469f, 0.47743f), // 6
        new Vector2(0.85380f, 0.42016f), // 7
        new Vector2(0.85291f, 0.36289f), // 8
        new Vector2(0.85203f, 0.30563f), // 9
        new Vector2(0.85114f, 0.24836f), // 10
        new Vector2(0.85026f, 0.19110f), // 11
        new Vector2(0.83278f, 0.13615f), // 12
        new Vector2(0.76366f, 0.10697f), // 13
        new Vector2(0.68103f, 0.11334f), // 14
        new Vector2(0.60202f, 0.13219f), // 15
        new Vector2(0.52103f, 0.14585f), // 16
        new Vector2(0.43819f, 0.14110f), // 17
        new Vector2(0.35892f, 0.12286f), // 18
        new Vector2(0.27837f, 0.10777f), // 19
        new Vector2(0.19718f, 0.11541f), // 20
        new Vector2(0.14709f, 0.15919f), // 21
        new Vector2(0.14300f, 0.21618f), // 22
        new Vector2(0.14395f, 0.27341f), // 23
        new Vector2(0.18229f, 0.32242f), // 24
        new Vector2(0.26041f, 0.33867f), // 25
        new Vector2(0.34411f, 0.33867f), // 26
        new Vector2(0.42782f, 0.33867f), // 27
        new Vector2(0.51152f, 0.33867f), // 28
        new Vector2(0.59514f, 0.33958f), // 29
        new Vector2(0.66383f, 0.36853f), // 30
        new Vector2(0.67355f, 0.42333f), // 31
        new Vector2(0.61727f, 0.46286f), // 32
        new Vector2(0.53443f, 0.46730f), // 33
        new Vector2(0.45072f, 0.46730f), // 34
        new Vector2(0.36702f, 0.46730f), // 35
        new Vector2(0.28833f, 0.48244f), // 36
        new Vector2(0.24698f, 0.53019f), // 37
        new Vector2(0.26702f, 0.58396f), // 38
        new Vector2(0.33674f, 0.61234f), // 39
        new Vector2(0.42031f, 0.61371f), // 40
        new Vector2(0.50395f, 0.61524f), // 41
        new Vector2(0.58008f, 0.63595f), // 42
        new Vector2(0.61712f, 0.68596f), // 43
        new Vector2(0.59650f, 0.74021f), // 44
        new Vector2(0.52856f, 0.77155f), // 45
        new Vector2(0.44606f, 0.76691f), // 46
        new Vector2(0.36464f, 0.75362f), // 47
        new Vector2(0.28268f, 0.74245f), // 48
        new Vector2(0.20591f, 0.76210f), // 49
        new Vector2(0.16780f, 0.81179f), // 50
        new Vector2(0.18794f, 0.86619f), // 51
        new Vector2(0.25591f, 0.89754f), // 52
        new Vector2(0.33942f, 0.89970f), // 53
        new Vector2(0.42313f, 0.89970f), // 54
        new Vector2(0.50683f, 0.89970f), // 55
        new Vector2(0.59054f, 0.89970f), // 56
        new Vector2(0.67424f, 0.89970f), // 57
        new Vector2(0.75788f, 0.89883f), // 58
        new Vector2(0.83042f, 0.87323f), // 59
    };

    static BuildPlayMatTrack()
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

        if (Object.FindAnyObjectByType<ERModularBase>() != null || GameObject.Find(EnvRootName) != null)
            return;

        SessionState.SetBool(AutoBuiltSessionKey, true);
        BuildTrackInActiveScene(saveScene: true);
        FrameSceneViewOnTrack();
    }

    [MenuItem("Tools/RC Simulation/Build Play Mat Track")]
    public static void BuildPlayMatTrackMenu()
    {
        if (SceneManager.GetActiveScene().path != ScenePath)
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                return;
            EditorSceneManager.OpenScene(ScenePath);
        }

        BuildTrackInActiveScene(saveScene: true);
        FrameSceneViewOnTrack();
    }

    public static void BuildFromBatch()
    {
        EditorSceneManager.OpenScene(ScenePath);
        BuildTrackInActiveScene(saveScene: true);
    }

    private static Vector3 UvToWorld(float u, float v, float y)
    {
        return new Vector3((u - 0.5f) * MatWidth, y, (0.5f - v) * MatLength);
    }

    private static void ConfigureTextures()
    {
        AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);

        ConfigureSingleTexture(
            RoadTexPath,
            wrapU: TextureWrapMode.Clamp,
            wrapV: TextureWrapMode.Repeat,
            maxSize: 2048,
            aniso: 8,
            npot: TextureImporterNPOTScale.ToNearest,
            compression: TextureImporterCompression.Uncompressed);

        ConfigureSingleTexture(
            BaseTexPath,
            wrapU: TextureWrapMode.Clamp,
            wrapV: TextureWrapMode.Clamp,
            maxSize: 2048,
            aniso: 8,
            npot: TextureImporterNPOTScale.None,
            compression: TextureImporterCompression.CompressedHQ);

        ConfigureSingleTexture(
            StartFinishTexPath,
            wrapU: TextureWrapMode.Clamp,
            wrapV: TextureWrapMode.Clamp,
            maxSize: 1024,
            aniso: 8,
            npot: TextureImporterNPOTScale.ToNearest,
            compression: TextureImporterCompression.CompressedHQ);
    }

    private static void ConfigureSingleTexture(
        string assetPath,
        TextureWrapMode wrapU,
        TextureWrapMode wrapV,
        int maxSize,
        int aniso,
        TextureImporterNPOTScale npot,
        TextureImporterCompression compression)
    {
        TextureImporter importer = AssetImporter.GetAtPath(assetPath) as TextureImporter;
        if (importer == null)
        {
            Debug.LogWarning($"[BuildPlayMatTrack] TextureImporter not found for {assetPath}");
            return;
        }

        bool dirty = false;
        if (importer.textureType != TextureImporterType.Default) { importer.textureType = TextureImporterType.Default; dirty = true; }
        if (!importer.sRGBTexture) { importer.sRGBTexture = true; dirty = true; }
        if (importer.wrapModeU != wrapU) { importer.wrapModeU = wrapU; dirty = true; }
        if (importer.wrapModeV != wrapV) { importer.wrapModeV = wrapV; dirty = true; }
        if (importer.filterMode != FilterMode.Trilinear) { importer.filterMode = FilterMode.Trilinear; dirty = true; }
        if (importer.anisoLevel != aniso) { importer.anisoLevel = aniso; dirty = true; }
        if (importer.maxTextureSize != maxSize) { importer.maxTextureSize = maxSize; dirty = true; }
        if (importer.npotScale != npot) { importer.npotScale = npot; dirty = true; }
        if (importer.textureCompression != compression) { importer.textureCompression = compression; dirty = true; }
        if (!importer.mipmapEnabled) { importer.mipmapEnabled = true; dirty = true; }

        if (dirty)
            importer.SaveAndReimport();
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

    private static Material GetOrCreateMaterial(string assetPath, Shader shader)
    {
        Material mat = AssetDatabase.LoadAssetAtPath<Material>(assetPath);
        if (mat == null)
        {
            mat = new Material(shader);
            AssetDatabase.CreateAsset(mat, assetPath);
        }
        else if (shader != null && mat.shader != shader)
        {
            mat.shader = shader;
        }
        return mat;
    }

    private static void CreateOrUpdateMaterials(
        out Material roadMat,
        out Material baseMat,
        out Material sfMat,
        out Material floorMat)
    {
        EnsureFolder(MaterialsDir);

        Texture2D roadTex = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadTexPath);
        Texture2D baseTex = AssetDatabase.LoadAssetAtPath<Texture2D>(BaseTexPath);
        Texture2D sfTex = AssetDatabase.LoadAssetAtPath<Texture2D>(StartFinishTexPath);

        Shader erRoadShader = Shader.Find("EasyRoads3D/ER Road");
        Shader urpLitShader = Shader.Find("Universal Render Pipeline/Lit");
        Shader roadShader = erRoadShader != null ? erRoadShader : urpLitShader;

        roadMat = GetOrCreateMaterial(RoadMatPath, roadShader);
        if (roadMat.HasProperty("_MainTex")) roadMat.SetTexture("_MainTex", roadTex);
        if (roadMat.HasProperty("_BaseMap")) roadMat.SetTexture("_BaseMap", roadTex);
        if (roadMat.HasProperty("_Color")) roadMat.SetColor("_Color", Color.white);
        if (roadMat.HasProperty("_BaseColor")) roadMat.SetColor("_BaseColor", Color.white);
        if (roadMat.HasProperty("_MainMetallicPower")) roadMat.SetFloat("_MainMetallicPower", 0f);
        if (roadMat.HasProperty("_MainSmoothnessPower")) roadMat.SetFloat("_MainSmoothnessPower", 0.15f);
        if (roadMat.HasProperty("_Metallic")) roadMat.SetFloat("_Metallic", 0f);
        if (roadMat.HasProperty("_Smoothness")) roadMat.SetFloat("_Smoothness", 0.15f);
        if (roadMat.HasProperty("_OffsetFactor")) roadMat.SetFloat("_OffsetFactor", -1f);
        if (roadMat.HasProperty("_OffsetUnit")) roadMat.SetFloat("_OffsetUnit", -1f);
        EditorUtility.SetDirty(roadMat);

        baseMat = GetOrCreateMaterial(BaseMatPath, urpLitShader);
        if (baseMat.HasProperty("_BaseMap")) baseMat.SetTexture("_BaseMap", baseTex);
        if (baseMat.HasProperty("_MainTex")) baseMat.SetTexture("_MainTex", baseTex);
        if (baseMat.HasProperty("_BaseColor")) baseMat.SetColor("_BaseColor", Color.white);
        if (baseMat.HasProperty("_Smoothness")) baseMat.SetFloat("_Smoothness", 0.12f);
        if (baseMat.HasProperty("_Metallic")) baseMat.SetFloat("_Metallic", 0f);
        EditorUtility.SetDirty(baseMat);

        sfMat = GetOrCreateMaterial(StartFinishMatPath, urpLitShader);
        if (sfMat.HasProperty("_BaseMap")) sfMat.SetTexture("_BaseMap", sfTex);
        if (sfMat.HasProperty("_MainTex")) sfMat.SetTexture("_MainTex", sfTex);
        if (sfMat.HasProperty("_BaseColor")) sfMat.SetColor("_BaseColor", Color.white);
        if (sfMat.HasProperty("_Smoothness")) sfMat.SetFloat("_Smoothness", 0.15f);
        if (sfMat.HasProperty("_Metallic")) sfMat.SetFloat("_Metallic", 0f);
        EditorUtility.SetDirty(sfMat);

        floorMat = GetOrCreateMaterial(FloorMatPath, urpLitShader);
        if (floorMat.HasProperty("_BaseColor")) floorMat.SetColor("_BaseColor", new Color(0.83f, 0.79f, 0.72f, 1f));
        if (floorMat.HasProperty("_Color")) floorMat.SetColor("_Color", new Color(0.83f, 0.79f, 0.72f, 1f));
        if (floorMat.HasProperty("_Smoothness")) floorMat.SetFloat("_Smoothness", 0.18f);
        if (floorMat.HasProperty("_Metallic")) floorMat.SetFloat("_Metallic", 0f);
        EditorUtility.SetDirty(floorMat);
    }

    private static void CleanupExistingTrack()
    {
        ERModularBase[] existingBases = Object.FindObjectsByType<ERModularBase>();
        for (int i = 0; i < existingBases.Length; i++)
        {
            if (existingBases[i] != null)
                Object.DestroyImmediate(existingBases[i].gameObject);
        }

        GameObject oldEnv = GameObject.Find(EnvRootName);
        if (oldEnv != null)
            Object.DestroyImmediate(oldEnv);

        GameObject oldSpawn = GameObject.Find(SpawnPointName);
        if (oldSpawn != null)
            Object.DestroyImmediate(oldSpawn);
    }

    public static void BuildTrackInActiveScene(bool saveScene)
    {
        ConfigureTextures();
        CreateOrUpdateMaterials(out Material roadMat, out Material baseMat, out Material sfMat, out Material floorMat);

        CleanupExistingTrack();

        // 1. Create EasyRoads3D Road Network (native prefab + ERModularBase)
        GameObject networkPrefab = Resources.Load<GameObject>("ER Road Network");
        if (networkPrefab == null)
        {
            Debug.LogError("[BuildPlayMatTrack] Could not load 'ER Road Network' prefab from EasyRoads3D Resources.");
            return;
        }

        GameObject networkGo = Object.Instantiate(networkPrefab);
        networkGo.name = RoadNetworkName;
        networkGo.transform.position = Vector3.zero;
        networkGo.transform.rotation = Quaternion.identity;

        ERModularBase baseScript = networkGo.GetComponent<ERModularBase>();
        baseScript.RoadNetworkInit();
        ERModularBase.isURP = true;
        baseScript.hideSurfaces = true;
        baseScript.showSurfaces = false;
        baseScript.ignoreTerrainAlerts = true;
        baseScript.roadMaterial = roadMat;

        // 2. Create EasyRoads3D road object (native ERProRoad prefab + ERModularRoad)
        GameObject roadPrefab = Resources.Load<GameObject>("ERProRoad");
        if (roadPrefab == null)
        {
            Debug.LogError("[BuildPlayMatTrack] Could not load 'ERProRoad' prefab from EasyRoads3D Resources.");
            return;
        }

        GameObject roadGo = Object.Instantiate(roadPrefab);
        roadGo.name = RoadObjectName;
        Transform parent = baseScript.roadObjectsParent != null ? baseScript.roadObjectsParent : networkGo.transform;
        roadGo.transform.SetParent(parent, false);
        roadGo.transform.localPosition = Vector3.zero;
        roadGo.transform.localRotation = Quaternion.identity;

        MeshFilter mf = roadGo.GetComponent<MeshFilter>();
        if (mf == null) mf = roadGo.AddComponent<MeshFilter>();
        mf.sharedMesh = new Mesh { name = "PlayMatTrackMesh" };

        MeshRenderer mr = roadGo.GetComponent<MeshRenderer>();
        if (mr == null) mr = roadGo.AddComponent<MeshRenderer>();
        mr.sharedMaterials = new Material[] { roadMat };
        mr.shadowCastingMode = ShadowCastingMode.Off;
        mr.receiveShadows = true;

        MeshCollider mc = roadGo.GetComponent<MeshCollider>();
        if (mc == null) mc = roadGo.AddComponent<MeshCollider>();
        PhysicsMaterial asphaltPhys = AssetDatabase.LoadAssetAtPath<PhysicsMaterial>(AsphaltPhysicsMatPath);
        if (asphaltPhys != null)
            mc.sharedMaterial = asphaltPhys;

        ERModularRoad road = roadGo.GetComponent<ERModularRoad>();
        road.baseScript = baseScript;
        road.roadName = RoadObjectName;
        road.roadType = (baseScript.roadTypes != null && baseScript.roadTypes.Count > 0) ? baseScript.roadTypes[0].id : 1;
        road.roadWidth = RoadWidth;
        road.faceDistance = FaceDistance;
        road.angleTreshold = 0f;
        road.subSegments = 1;
        road.uvTiling = UvTiling;
        road.planarUVs = false;
        road.flipNormals = false;
        road.vertexColor = Color.white;
        road.isSideObject = false;
        road.isCustomRoad = false;
        road.snapToTerrain = false;
        road.terrainDeformation = false;
        road.followTerrainContours = false;
        road.castShadow = false;
        road.hasMeshCollider = true;
        road.doSurroundingSurfaces = false;
        road.indent = 0.5f;
        road.surrounding = 0.5f;
        road.layer = 0;
        road.tag = "Untagged";
        road.roadMaterial = roadMat;
        road.roadMaterials = new Material[] { roadMat };
        road.roadPhysicsMaterial = asphaltPhys;

        road.roadShape = new List<Vector2>
        {
            new Vector2(RoadWidth * 0.5f, 0f),
            new Vector2(-RoadWidth * 0.5f, 0f),
        };
        road.roadShapeUVs = new List<float> { 0f, 1f };
        road.roadShapeUVs2 = new List<float> { 0f, 1f };
        road.doConnectionTri = new List<bool> { true, true };
        road.hardEdge = new List<bool> { false, false };
        road.roadShapeMaterialInts = new List<int> { 0, 0 };
        road.roadShapeMaterialIntCounts = new List<int> { 2 };
        road.nodeDistance = new List<float> { 0f, 1f };
        road.roadShapeCols = 2;
        road.subMeshCount = 1;

        road.markersExt = new List<ERMarkerExt>(TrackMarkersUV.Length);
        for (int i = 0; i < TrackMarkersUV.Length; i++)
        {
            Vector2 uv = TrackMarkersUV[i];
            Vector3 worldPos = UvToWorld(uv.x, uv.y, RoadY);
            ERMarkerExt marker = ERMarkerExt.CreateInstance(worldPos, road, i);
            marker.controlType = 0;
            marker.splineStrength = 0.5f;
            marker.leftIndent = 0.5f;
            marker.rightIndent = 0.5f;
            marker.leftSurrounding = 0.5f;
            marker.rightSurrounding = 0.5f;
            road.markersExt.Add(marker);
        }

        road.closedTrack = true;
        baseScript.ODCDDDDCDQ = road;

        baseScript.UpdateQueue();
        road.OCQCCOOCOQ(false, false, true);

        // Post-build normal orientation check
        Mesh builtMesh = mf.sharedMesh;
        if (builtMesh != null && builtMesh.normals != null && builtMesh.normals.Length > 0 && builtMesh.normals[0].y < -0.5f)
        {
            road.flipNormals = true;
            road.OCQCCOOCOQ(false, false, true);
            builtMesh = mf.sharedMesh;
        }

        // Hide EasyRoads3D's white edit-mode surface mesh so printed play mat artwork stays clean
        if (road.surfaceMesh != null)
        {
            MeshRenderer surfMr = road.surfaceMesh.GetComponent<MeshRenderer>();
            if (surfMr != null) surfMr.enabled = false;
            MeshCollider surfMc = road.surfaceMesh.GetComponent<MeshCollider>();
            if (surfMc != null) surfMc.enabled = false;
            road.surfaceMesh.SetActive(false);
        }

        mr.sharedMaterials = new Material[] { roadMat };
        if (builtMesh != null)
        {
            mc.sharedMesh = null;
            mc.sharedMesh = builtMesh;
        }

        int vertCount = builtMesh != null ? builtMesh.vertexCount : 0;
        int triCount = builtMesh != null && builtMesh.triangles != null ? builtMesh.triangles.Length / 3 : 0;
        Debug.Log($"[BuildPlayMatTrack] EasyRoads3D track built: {road.markersExt.Count} markers, {vertCount} verts, {triCount} tris, closed={road.closedTrack}");

        // 3. Build Play Mat Environment
        GameObject envRoot = new GameObject(EnvRootName);
        envRoot.transform.position = Vector3.zero;

        GameObject matQuad = GameObject.CreatePrimitive(PrimitiveType.Quad);
        matQuad.name = "PlayMatSurface";
        matQuad.transform.SetParent(envRoot.transform, false);
        matQuad.transform.position = Vector3.zero;
        matQuad.transform.rotation = Quaternion.Euler(90f, 0f, 0f);
        matQuad.transform.localScale = new Vector3(MatWidth, MatLength, 1f);
        MeshRenderer matMr = matQuad.GetComponent<MeshRenderer>();
        matMr.sharedMaterial = baseMat;
        matMr.shadowCastingMode = ShadowCastingMode.Off;
        matMr.receiveShadows = true;
        Collider matOldCol = matQuad.GetComponent<Collider>();
        if (matOldCol != null) Object.DestroyImmediate(matOldCol);

        GameObject matColGo = new GameObject("PlayMatCollider");
        matColGo.transform.SetParent(envRoot.transform, false);
        matColGo.transform.localPosition = Vector3.zero;
        BoxCollider matBox = matColGo.AddComponent<BoxCollider>();
        matBox.center = new Vector3(0f, -0.05f, 0f);
        matBox.size = new Vector3(MatWidth, 0.1f, MatLength);

        GameObject sfQuad = GameObject.CreatePrimitive(PrimitiveType.Quad);
        sfQuad.name = "StartFinishLine";
        sfQuad.transform.SetParent(envRoot.transform, false);
        sfQuad.transform.position = UvToWorld(StartFinishU, StartFinishV, RoadY + 0.007f);
        sfQuad.transform.rotation = Quaternion.Euler(90f, 0f, 0f);
        sfQuad.transform.localScale = new Vector3(RoadWidth * 0.96f, 0.90f, 1f);
        MeshRenderer sfMr = sfQuad.GetComponent<MeshRenderer>();
        sfMr.sharedMaterial = sfMat;
        sfMr.shadowCastingMode = ShadowCastingMode.Off;
        sfMr.receiveShadows = true;
        Collider sfCol = sfQuad.GetComponent<Collider>();
        if (sfCol != null) Object.DestroyImmediate(sfCol);

        GameObject floorQuad = GameObject.CreatePrimitive(PrimitiveType.Quad);
        floorQuad.name = "RoomFloor";
        floorQuad.transform.SetParent(envRoot.transform, false);
        floorQuad.transform.position = new Vector3(0f, -0.02f, 0f);
        floorQuad.transform.rotation = Quaternion.Euler(90f, 0f, 0f);
        floorQuad.transform.localScale = new Vector3(60f, 60f, 1f);
        MeshRenderer floorMr = floorQuad.GetComponent<MeshRenderer>();
        floorMr.sharedMaterial = floorMat;
        floorMr.shadowCastingMode = ShadowCastingMode.Off;
        floorMr.receiveShadows = true;

        // 4. Car Spawn Point (just past Start/Finish on the right straightaway facing +Z, clear dashes ahead)
        GameObject spawnGo = new GameObject(SpawnPointName);
        spawnGo.transform.position = UvToWorld(0.856f, 0.5565f, RoadY + 0.02f);
        spawnGo.transform.rotation = Quaternion.identity;

        // 5. Frame Main Camera cleanly over full track
        Camera mainCam = Camera.main;
        if (mainCam != null)
        {
            mainCam.transform.position = new Vector3(0f, 28f, -13f);
            mainCam.transform.rotation = Quaternion.Euler(65f, 0f, 0f);
        }

        // 6. Save assets & scene
        Scene scene = SceneManager.GetActiveScene();
        EditorSceneManager.MarkSceneDirty(scene);
        AssetDatabase.SaveAssets();
        if (saveScene)
            EditorSceneManager.SaveScene(scene);
    }

    private static void FrameSceneViewOnTrack()
    {
        if (SceneView.lastActiveSceneView == null)
            return;
        Bounds bounds = new Bounds(Vector3.zero, new Vector3(MatWidth, 1f, MatLength));
        SceneView.lastActiveSceneView.Frame(bounds, instant: true);
    }
}
