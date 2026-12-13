using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

namespace UAIB.Editor
{
    /// <summary>
    /// Standalone Player build:
    ///   Unity.exe -batchmode -projectPath UnityProject -executeMethod UAIB.Editor.BuildCli.BuildPlayer
    ///             [-uaibBuildOut builds/Player/UAIBench.exe] [-uaibScripting IL2CPP|Mono] [-uaibFilter ...]
    /// </summary>
    public static class BuildCli
    {
        const string k_ScenePath = "Assets/Benchmark/Scenes/PlayerBench.unity";
        const string k_RegistryPath = "Assets/Resources/UAIB/ModelRegistry.asset";

        public static void BuildPlayer()
        {
            var code = 0;
            try
            {
                var args = CliArgs.FromEnvironment();
                var outPath = Path.GetFullPath(Path.Combine(BenchmarkCli.RepoRoot, args.Get("uaibBuildOut", "builds/Player/UAIBench.exe")));
                var scripting = args.Get("uaibScripting", "IL2CPP");
                code = Build(outPath, scripting, args.Get("uaibFilter", "")) ? 0 : 1;
            }
            catch (Exception e)
            {
                Debug.LogException(e);
                code = 1;
            }
            if (Application.isBatchMode) EditorApplication.Exit(code);
        }

        public static void ConfigurePlayerSettings(string scripting)
        {
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.StandaloneWindows64, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.StandaloneWindows64, new[] { GraphicsDeviceType.Direct3D12 });
            PlayerSettings.SetScriptingBackend(UnityEditor.Build.NamedBuildTarget.Standalone,
                scripting.Equals("Mono", StringComparison.OrdinalIgnoreCase) ? ScriptingImplementation.Mono2x : ScriptingImplementation.IL2CPP);
            PlayerSettings.runInBackground = true;
            PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
            PlayerSettings.defaultScreenWidth = 640;
            PlayerSettings.defaultScreenHeight = 360;
            PlayerSettings.resizableWindow = true;
            PlayerSettings.visibleInBackground = true;
            PlayerSettings.productName = "UAIBench";
            PlayerSettings.companyName = "UAIB";
            AssetDatabase.SaveAssets();
        }

        public static void EnsureScene()
        {
            Directory.CreateDirectory(Path.GetDirectoryName(k_ScenePath)!);
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var cam = new GameObject("Main Camera", typeof(Camera));
            cam.tag = "MainCamera";
            new GameObject("PlayerBenchmark", typeof(PlayerBenchmark));
            EditorSceneManager.SaveScene(scene, k_ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(k_ScenePath, true) };
        }

        public static ModelRegistry BuildRegistry(string filter)
        {
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            var manifest = BenchManifest.Load();
            Directory.CreateDirectory(Path.GetDirectoryName(k_RegistryPath)!);
            var reg = AssetDatabase.LoadAssetAtPath<ModelRegistry>(k_RegistryPath);
            if (reg == null)
            {
                reg = ScriptableObject.CreateInstance<ModelRegistry>();
                AssetDatabase.CreateAsset(reg, k_RegistryPath);
            }
            reg.items.Clear();
            foreach (var e in BenchManifest.Filter(manifest.entries, filter).Where(e => e.export_ok))
            {
                var asset = ImportBenchmark.LoadAsset(e);
                if (asset != null) reg.items.Add(new RegistryItem { id = e.id, asset = asset });
            }
            EditorUtility.SetDirty(reg);
            AssetDatabase.SaveAssets();
            Debug.Log($"[UAIB] registry: {reg.items.Count} model assets");
            return reg;
        }

        public static bool Build(string outPath, string scripting, string filter)
        {
            ConfigurePlayerSettings(scripting);
            EnsureScene();
            BuildRegistry(filter);
            var options = new BuildPlayerOptions
            {
                scenes = new[] { k_ScenePath },
                locationPathName = outPath,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None,
            };
            var report = BuildPipeline.BuildPlayer(options);
            Debug.Log($"[UAIB] build {report.summary.result} -> {outPath} ({report.summary.totalSize / 1e6:F1} MB, {report.summary.totalTime.TotalSeconds:F0}s)");
            return report.summary.result == BuildResult.Succeeded;
        }
    }
}
