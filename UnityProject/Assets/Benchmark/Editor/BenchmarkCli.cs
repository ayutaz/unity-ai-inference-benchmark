using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace UAIB.Editor
{
    /// <summary>
    /// Batchmode entry points.
    ///   Unity.exe -batchmode -projectPath UnityProject -executeMethod UAIB.Editor.BenchmarkCli.RunEditor
    ///             [-uaibOut results/raw/x.json] [-uaibFilter pytorch/,litert/cnn] [-uaibBackends CPU,GPUCompute]
    ///             [-uaibWarmup 20] [-uaibIters 100] [-uaibTrials 5] [-uaibImportTrials 5] [-uaibSkipRun]
    /// </summary>
    public static class BenchmarkCli
    {
        public static string RepoRoot => Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));

        public static void RunEditor()
        {
            var code = 0;
            try { RunEditorInternal(CliArgs.FromEnvironment()); }
            catch (Exception e)
            {
                Debug.LogException(e);
                code = 1;
            }
            if (Application.isBatchMode) EditorApplication.Exit(code);
        }

        public static RunReport RunEditorInternal(CliArgs args)
        {
            var cfg = PlayerBenchmark.ConfigFromArgs(args);
            cfg.gpuTimerFrames = 0;
            var backends = PlayerBenchmark.ParseBackends(args.Get("uaibBackends", "CPU,GPUCompute"));
            var stamp = DateTime.Now.ToString("yyyyMMdd_HHmmss");
            var outPath = Path.GetFullPath(Path.Combine(RepoRoot, args.Get("uaibOut", $"results/raw/unity_editor_{stamp}.json")));
            var outputsDir = Path.Combine(Path.GetDirectoryName(outPath)!, Path.GetFileNameWithoutExtension(outPath) + "_outputs");
            var skipRun = args.Has("uaibSkipRun");

            var sw = Stopwatch.StartNew();
            var manifest = BenchManifest.Load();
            var entries = BenchManifest.Filter(manifest.entries, args.Get("uaibFilter", "")).ToList();
            var report = new RunReport { environment = EnvironmentInfo.Capture("editor"), config = cfg };
            Debug.Log($"[UAIB] editor benchmark: {entries.Count} entries, backends={string.Join(",", backends)}, api={SystemInfo.graphicsDeviceType}");

            foreach (var e in entries)
            {
                var mr = ModelSuite.NewReport(e);
                report.models.Add(mr);
                Debug.Log($"[UAIB] {e.id}");
                if (!e.export_ok)
                {
                    mr.loadError = "export failed";
                    continue;
                }
                mr.import = ImportBenchmark.Measure(e, cfg.importTrials);
                Debug.Log($"  import ok={mr.import.ok} p50={mr.import.times?.p50:F1}ms errors={string.Join(" | ", mr.import.errors.Take(3))}");
                var asset = ImportBenchmark.LoadAsset(e);
                if (asset == null)
                {
                    mr.loadError = "no ModelAsset";
                    continue;
                }
                ModelSuite.FillLoad(mr, asset, cfg, out var model, e.sentis_quantize);
                if (!mr.loadOk || skipRun) continue;
                ModelSuite.RunBackends(mr, e, model, backends, cfg, BenchManifest.DataRoot, outputsDir, Debug.Log);
                // write incrementally so a crash keeps partial results
                Write(report, outPath, sw);
            }
            Write(report, outPath, sw);
            Debug.Log($"[UAIB] wrote {outPath} ({report.models.Count} models, {sw.Elapsed.TotalSeconds:F1}s)");
            return report;
        }

        static void Write(RunReport report, string path, Stopwatch sw)
        {
            report.totalSeconds = sw.Elapsed.TotalSeconds;
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(path, JsonUtility.ToJson(report, true));
        }

        /// <summary>Import every model once (no timing) and write the Player registry.</summary>
        public static void ImportAllAndBuildRegistry()
        {
            var code = 0;
            try { BuildCli.BuildRegistry(CliArgs.FromEnvironment().Get("uaibFilter", "")); }
            catch (Exception e)
            {
                Debug.LogException(e);
                code = 1;
            }
            if (Application.isBatchMode) EditorApplication.Exit(code);
        }
    }
}
