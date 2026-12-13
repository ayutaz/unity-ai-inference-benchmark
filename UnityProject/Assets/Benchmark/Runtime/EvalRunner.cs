using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Unity.InferenceEngine;
using UnityEngine;

namespace UAIB
{
    [Serializable]
    public class EvalRun
    {
        public string id, backend, sentisQuantize;
        public bool ok, skipped;
        public string error;
        public int count;
        public int[] outputShape;
        public string outputFile; // relative to the report's _outputs directory
        public double seconds;
    }

    [Serializable]
    public class EvalReport
    {
        public EnvironmentInfo environment;
        public List<EvalRun> runs = new();
        public double totalSeconds;
    }

    /// <summary>
    /// Real-image evaluation: runs every sample of an entry's eval_set once (batch 1, one worker) and writes the first
    /// output of all samples as one npy [N, ...]. Scoring (Top-1 agreement / accuracy) is done in python common.realimages.
    /// </summary>
    public static class EvalRunner
    {
        public static float[] RunSamples(Model model, BackendType backend, float[] stacked, int[] shape, out int[] outShape)
        {
            var n = shape[0];
            var sampleShape = new[] { 1 }.Concat(shape.Skip(1)).ToArray();
            var per = sampleShape.Aggregate(1, (a, b) => a * b);
            if (per * n != stacked.Length) throw new ArgumentException($"input has {stacked.Length} values, expected {per * n}");
            var sample = new float[per];
            float[] result = null;
            outShape = null;
            using var worker = new Worker(model, backend);
            using var input = new Tensor<float>(new TensorShape(sampleShape), sample);
            for (var i = 0; i < n; i++)
            {
                Array.Copy(stacked, i * per, sample, 0, per);
                input.Upload(sample);
                worker.Schedule(input);
                var output = worker.PeekOutput() as Tensor<float>
                             ?? throw new InvalidOperationException("the first output is not a float tensor");
                var values = output.DownloadToArray();
                if (result == null)
                {
                    result = new float[values.Length * n];
                    outShape = new[] { n }.Concat(output.shape.ToArray().Skip(1)).ToArray();
                }
                Array.Copy(values, 0, result, i * values.Length, values.Length);
            }
            return result;
        }

        public static EvalRun Run(EntryJson e, Model model, BackendType backend, string dataRoot, string outputsDir)
        {
            var run = new EvalRun { id = e.id, backend = backend.ToString(), sentisQuantize = e.sentis_quantize ?? "", count = e.eval_set.count };
            if (backend != BackendType.CPU && !MemoryProbe.HasHardwareGpu)
            {
                run.skipped = true;
                run.error = $"GPU unavailable: graphics device is '{SystemInfo.graphicsDeviceName}'. Not measured.";
                return run;
            }
            var sw = Stopwatch.StartNew();
            try
            {
                var npy = Npy.Read(Path.Combine(dataRoot, e.eval_set.input.file));
                var outputs = RunSamples(model, backend, npy.ToFloat(), npy.shape, out var outShape);
                run.outputShape = outShape;
                run.outputFile = $"{e.id.Replace("/", "__")}__{backend}.npy";
                Npy.WriteFloat(Path.Combine(outputsDir, run.outputFile), outputs, outShape);
                run.ok = true;
            }
            catch (Exception ex)
            {
                run.error = BenchmarkRunner.DescribeException(ex);
            }
            run.seconds = sw.Elapsed.TotalSeconds;
            return run;
        }

        public static string OutputsDir(string reportPath) =>
            Path.Combine(Path.GetDirectoryName(Path.GetFullPath(reportPath)) ?? ".", Path.GetFileNameWithoutExtension(reportPath) + "_outputs");

        public static void Write(EvalReport report, string path, Stopwatch sw)
        {
            report.totalSeconds = sw.Elapsed.TotalSeconds;
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
            File.WriteAllText(path, JsonUtility.ToJson(report, true));
        }
    }
}
