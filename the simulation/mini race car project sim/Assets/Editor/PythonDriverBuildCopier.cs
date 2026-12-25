#if ENABLE_PYTHON_BRIDGE_COPY
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEngine;

/// <summary>
/// Legacy Python bridge build copier (disabled by default for the pure native C# build).
/// Define ENABLE_PYTHON_BRIDGE_COPY in Player Settings to re-enable copying
/// Assets/DrivepythoonCode into <Build>_Data/StreamingAssets/DrivepythoonCode.
/// </summary>
public class PythonDriverBuildCopier : IPostprocessBuildWithReport
{
    public int callbackOrder => 0;

    private static readonly HashSet<string> SkipDirNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        "__pycache__",
        "graphify-out",
        "logs",
        ".git",
        ".vscode"
    };

    public void OnPostprocessBuild(BuildReport report)
    {
        if (report == null)
            return;

        BuildTarget target = report.summary.platform;
        if (target != BuildTarget.StandaloneWindows && target != BuildTarget.StandaloneWindows64)
        {
            Debug.LogWarning($"[PythonDriverBuildCopier] Skipping Python driver copy for unsupported build target: {target}.");
            return;
        }

        string exePath = report.summary.outputPath;
        if (string.IsNullOrEmpty(exePath))
        {
            Debug.LogWarning("[PythonDriverBuildCopier] Build output path is empty; cannot copy DrivepythoonCode.");
            return;
        }

        string sourceDir = Path.Combine(Application.dataPath, "DrivepythoonCode");
        if (!Directory.Exists(sourceDir))
        {
            Debug.LogWarning($"[PythonDriverBuildCopier] Source folder missing: {sourceDir}");
            return;
        }

        string buildDir = Path.GetDirectoryName(exePath);
        string exeName = Path.GetFileNameWithoutExtension(exePath);
        string dataDir = Path.Combine(buildDir ?? "", exeName + "_Data");
        string destDir = Path.Combine(dataDir, "StreamingAssets", "DrivepythoonCode");

        int copiedCount = CopyDirectoryFiltered(sourceDir, destDir);
        Debug.Log($"[PythonDriverBuildCopier] Copied {copiedCount} Python driver files to {destDir}");
    }

    private static int CopyDirectoryFiltered(string sourceDir, string destDir)
    {
        Directory.CreateDirectory(destDir);
        int count = 0;

        string[] files = Directory.GetFiles(sourceDir);
        for (int i = 0; i < files.Length; i++)
        {
            string file = files[i];
            if (file.EndsWith(".meta", StringComparison.OrdinalIgnoreCase) ||
                file.EndsWith(".pyc", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            string targetFile = Path.Combine(destDir, Path.GetFileName(file));
            File.Copy(file, targetFile, overwrite: true);
            count++;
        }

        string[] subDirs = Directory.GetDirectories(sourceDir);
        for (int i = 0; i < subDirs.Length; i++)
        {
            string subDir = subDirs[i];
            string dirName = Path.GetFileName(subDir);
            if (SkipDirNames.Contains(dirName))
                continue;

            count += CopyDirectoryFiltered(subDir, Path.Combine(destDir, dirName));
        }

        return count;
    }
}
#endif
