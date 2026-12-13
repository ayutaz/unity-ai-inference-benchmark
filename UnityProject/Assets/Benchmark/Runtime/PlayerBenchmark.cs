using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Unity.InferenceEngine;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace UAIB
{
    /// <summary>
    /// Standalone Player entry point. Command line:
    ///   UAIBench.exe -uaibOut path\to\result.json [-uaibFilter a,b] [-uaibBackends CPU,GPUCompute] [-uaibIters 100] ...
    /// </summary>
    public class PlayerBenchmark : MonoBehaviour
    {
        IEnumerator Start()
        {
            Application.runInBackground = true;
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = -1;
            var args = CliArgs.FromEnvironment();
            var cfg = ConfigFromArgs(args);
            var outPath = args.Get("uaibOut", Path.Combine(Application.persistentDataPath, "unity_player.json"));
            var backends = ParseBackends(args.Get("uaibBackends", "CPU,GPUCompute"));
            var sw = Stopwatch.StartNew();
            var report = new RunReport { environment = EnvironmentInfo.Capture("player"), config = cfg };

            yield return null; // let the first frame render
            var registry = Resources.Load<ModelRegistry>(ModelRegistry.ResourcePath);
            var manifest = BenchManifest.Load();
            var assets = registry != null ? registry.items.ToDictionary(i => i.id, i => i.asset) : new Dictionary<string, ModelAsset>();
            var outputsDir = Path.Combine(Path.GetDirectoryName(outPath) ?? ".", Path.GetFileNameWithoutExtension(outPath) + "_outputs");
            var entries = BenchManifest.Filter(manifest.entries, args.Get("uaibFilter", "")).ToList();
            Debug.Log($"[UAIB] player benchmark: {entries.Count} entries, backends={string.Join(",", backends)}");

            foreach (var e in entries)
            {
                var mr = ModelSuite.NewReport(e);
                report.models.Add(mr);
                if (!e.export_ok || !assets.TryGetValue(e.id, out var asset) || asset == null)
                {
                    mr.loadOk = false;
                    mr.loadError = !e.export_ok ? "export failed" : "not imported (not in registry)";
                    continue;
                }
                Debug.Log($"[UAIB] {e.id}");
                ModelSuite.FillLoad(mr, asset, cfg, out var model, e.sentis_quantize);
                if (!mr.loadOk) continue;
                ModelSuite.RunBackends(mr, e, model, backends, cfg, BenchManifest.DataRoot, outputsDir, Debug.Log);

                // pure GPU time (timestamp queries need frames to advance)
                if (backends.Contains(BackendType.GPUCompute) && cfg.gpuTimerFrames > 0)
                {
                    var primary = mr.runs.FirstOrDefault(r => r.backend == nameof(BackendType.GPUCompute) && r.inputTag == "b1" && r.ok);
                    if (primary != null)
                    {
                        var set = ModelSuite.LoadInputSet("b1", e.inputs, null, BenchManifest.DataRoot);
                        yield return BenchmarkRunner.MeasureGpu(model, set, cfg.gpuTimerFrames, (st, note) => { primary.gpu = st; primary.gpuNote = note; });
                        Debug.Log($"  GPU timer p50={primary.gpu.p50:F3}ms ({primary.gpuNote})");
                    }
                }
                yield return null;
            }

            report.totalSeconds = sw.Elapsed.TotalSeconds;
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath))!);
            File.WriteAllText(outPath, JsonUtility.ToJson(report, true));
            Debug.Log($"[UAIB] wrote {outPath} in {report.totalSeconds:F1}s");
            Application.Quit(0);
        }

        public static BenchmarkConfig ConfigFromArgs(CliArgs a) => new()
        {
            warmup = a.GetInt("uaibWarmup", 20),
            iterations = a.GetInt("uaibIters", 100),
            trials = a.GetInt("uaibTrials", 5),
            importTrials = a.GetInt("uaibImportTrials", 5),
            loadTrials = a.GetInt("uaibLoadTrials", 5),
            extraSetIterations = a.GetInt("uaibExtraIters", 20),
            gpuTimerFrames = a.GetInt("uaibGpuFrames", 100),
        };

        public static BackendType[] ParseBackends(string s) =>
            s.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => (BackendType)Enum.Parse(typeof(BackendType), x.Trim())).ToArray();
    }
}
