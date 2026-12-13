using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Unity.InferenceEngine;

namespace UAIB
{
    /// <summary>Loads inputs / references from the manifest and runs every measurement for one model entry.</summary>
    public static class ModelSuite
    {
        public static InputSet LoadInputSet(string tag, IEnumerable<TensorSpecJson> inputs, IEnumerable<ReferenceJson> refs, string dataRoot)
        {
            var set = new InputSet { tag = tag };
            foreach (var spec in inputs)
            {
                var npy = Npy.Read(Path.Combine(dataRoot, spec.file));
                set.tensors.Add(new InputData
                {
                    name = spec.name, shape = npy.shape, isInt = !npy.IsFloat,
                    floats = npy.IsFloat ? npy.ToFloat() : null, ints = npy.IsFloat ? null : npy.ToInt(),
                });
            }
            foreach (var r in refs ?? Enumerable.Empty<ReferenceJson>())
            {
                if (r.files == null) continue;
                var arrays = r.files.Select(f => Path.Combine(dataRoot, f)).Where(File.Exists).Select(p => Npy.Read(p).ToFloat()).ToList();
                if (arrays.Count == r.files.Length) set.references[r.runtime] = arrays;
            }
            return set;
        }

        public static List<InputSet> LoadAllInputSets(EntryJson e, string dataRoot)
        {
            var sets = new List<InputSet> { LoadInputSet("b1", e.inputs, e.references, dataRoot) };
            foreach (var x in e.extra_input_sets ?? new List<InputSetJson>())
                sets.Add(LoadInputSet(x.tag, x.inputs, x.references, dataRoot));
            return sets;
        }

        static float[] Dequantize(float[] v, TensorSpecJson spec)
        {
            if (spec == null || spec.quant_scale <= 0) return v;
            return v.Select(q => spec.quant_scale * (q - spec.quant_zero_point)).ToArray();
        }

        public static void ComputeErrors(InferenceResult r, EntryJson e, InputSet set)
        {
            r.errors.Clear();
            if (!r.ok) return;
            foreach (var kv in set.references)
            {
                for (var i = 0; i < r.outputs.Count && i < kv.Value.Count; i++)
                {
                    var spec = e.outputs != null && i < e.outputs.Count ? e.outputs[i] : null;
                    var outVals = Dequantize(r.outputs[i].values, spec);
                    var err = ErrorMetrics.Compute(outVals, kv.Value[i]);
                    err.reference = kv.Key;
                    err.outputIndex = i;
                    if (e.task == "classification" && r.outputs[i].shape.Length > 0)
                        err.top1 = ErrorMetrics.Top1Agreement(outVals, kv.Value[i], r.outputs[i].shape[^1]);
                    r.errors.Add(err);
                }
            }
        }

        public static void FillLoad(ModelReport report, ModelAsset asset, BenchmarkConfig cfg, out Model model, string quantize = null)
        {
            model = null;
            try
            {
                report.memBeforeLoad = MemoryProbe.Snapshot();
                var times = new List<double>();
                for (var i = 0; i < Math.Max(1, cfg.loadTrials); i++)
                {
                    var t0 = Stopwatch.GetTimestamp();
                    model = ModelLoader.Load(asset);
                    times.Add((Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency);
                }
                report.load = Stats.Summarize(times);
                report.memAfterLoad = MemoryProbe.Snapshot();
                report.loadOk = true;
                report.sentisQuantize = quantize ?? "";
                report.quantizeMs = ApplyQuantization(ref model, quantize);
                report.graph = GraphDump.Describe(model);
                using var counter = new CountingStream();
                if (report.quantizeMs >= 0) ModelWriter.Save(counter, model); // size after Sentis-side quantization
                else ModelWriter.Save(counter, asset);
                report.sentisSerializedBytes = counter.Length;
            }
            catch (Exception ex)
            {
                report.loadOk = false;
                report.loadError = $"{ex.GetType().Name}: {ex.Message}";
            }
        }

        /// <summary>
        /// Weight-only quantization by Sentis (ModelQuantizer), followed by ModelWriter.Save -> ModelLoader.Load as in the
        /// "Quantize a Model" docs. In Sentis 2.6.1 the in-memory result of QuantizeWeights cannot be executed directly
        /// (Float16: KeyNotFoundException in ModelStorage.GetTensor, Uint8: NullReferenceException in DequantizeUint8).
        /// Returns elapsed ms (quantize + serialize + load), or -1 when not requested.
        /// </summary>
        public static double ApplyQuantization(ref Model model, string quantize)
        {
            if (string.IsNullOrEmpty(quantize)) return -1;
            var type = (QuantizationType)Enum.Parse(typeof(QuantizationType), quantize);
            var t0 = Stopwatch.GetTimestamp();
            ModelQuantizer.QuantizeWeights(type, ref model);
            using (var s = new MemoryStream())
            {
                ModelWriter.Save(s, model);
                s.Position = 0;
                model = ModelLoader.Load(s);
            }
            return (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
        }

        public static void RunBackends(ModelReport report, EntryJson e, Model model, IEnumerable<BackendType> backends,
            BenchmarkConfig cfg, string dataRoot, string outputsDir, Action<string> log = null)
        {
            List<InputSet> sets;
            try { sets = LoadAllInputSets(e, dataRoot); }
            catch (Exception ex)
            {
                report.runs.Add(new InferenceResult { ok = false, error = "input load failed: " + ex.Message });
                return;
            }
            var extraCfg = new BenchmarkConfig { warmup = Math.Min(5, cfg.warmup), iterations = cfg.extraSetIterations, trials = 1 };
            foreach (var backend in backends)
            {
                for (var si = 0; si < sets.Count; si++)
                {
                    var set = sets[si];
                    var r = BenchmarkRunner.Run(model, backend, set, si == 0 ? cfg : extraCfg);
                    ComputeErrors(r, e, set);
                    if (r.ok && !string.IsNullOrEmpty(outputsDir))
                    {
                        for (var i = 0; i < r.outputs.Count; i++)
                        {
                            var rel = $"{e.id}/{backend}_{set.tag}_{i}.npy";
                            Npy.WriteFloat(Path.Combine(outputsDir, rel), r.outputs[i].values, r.outputs[i].shape);
                            r.outputFiles.Add(rel);
                        }
                    }
                    report.runs.Add(r);
                    var worst = r.errors.Count > 0 ? r.errors.Max(x => x.maxAbs) : double.NaN;
                    log?.Invoke(r.ok
                        ? $"  {backend,-10} {set.tag,-4} resident p50={r.resident.p50:F3}ms e2e p50={r.e2e.p50:F3}ms first={r.firstInferenceMs:F1}ms maxAbsErr={worst:G3}"
                        : $"  {backend,-10} {set.tag,-4} FAILED {r.error}");
                }
            }
        }

        public static ModelReport NewReport(EntryJson e) => new()
        {
            id = e.id, track = e.track, model = e.model, variant = e.variant, format = e.format, precision = e.precision,
            category = e.category, task = e.task, exportOk = e.export_ok, exportError = e.export_error ?? "",
            sourceFileBytes = e.file_size_bytes,
        };

        sealed class CountingStream : Stream
        {
            long m_Length;
            public override bool CanRead => false;
            public override bool CanSeek => false;
            public override bool CanWrite => true;
            public override long Length => m_Length;
            public override long Position { get => m_Length; set => throw new NotSupportedException(); }
            public override void Flush() { }
            public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
            public override void SetLength(long value) => throw new NotSupportedException();
            public override void Write(byte[] buffer, int offset, int count) => m_Length += count;
        }
    }
}
