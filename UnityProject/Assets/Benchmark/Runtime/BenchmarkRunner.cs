using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Profiling;
using UnityEngine.Rendering;

namespace UAIB
{
    /// <summary>
    /// Inference benchmark for one model / backend / input set. Shared by the Editor (batchmode) runner,
    /// the Standalone Player and the tests. Failures are captured in the result instead of being thrown.
    /// </summary>
    public static class BenchmarkRunner
    {
        static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;

        sealed class Session : IDisposable
        {
            public Worker worker;
            public readonly List<Tensor> inputs = new();
            readonly Model m_Model;
            readonly BackendType m_Backend;
            readonly InputSet m_Set;
            readonly int[] m_Order;

            public Session(Model model, BackendType backend, InputSet set)
            {
                m_Model = model;
                m_Backend = backend;
                m_Set = set;
                var order = m_Order = MatchInputs(model, set);
                for (var i = 0; i < model.inputs.Count; i++)
                {
                    var d = set.tensors[order[i]];
                    var shape = new TensorShape(d.shape);
                    if (model.inputs[i].dataType == DataType.Int)
                        inputs.Add(new Tensor<int>(shape, d.ints ?? d.floats.Select(f => (int)f).ToArray()));
                    else
                        inputs.Add(new Tensor<float>(shape, d.floats ?? d.ints.Select(x => (float)x).ToArray()));
                }
            }

            public void CreateWorker()
            {
                worker?.Dispose();
                worker = new Worker(m_Model, m_Backend);
                for (var i = 0; i < inputs.Count; i++) worker.SetInput(i, inputs[i]);
            }

            public void Upload()
            {
                for (var i = 0; i < inputs.Count; i++)
                {
                    var d = m_Set.tensors[m_Order[i]];
                    if (inputs[i] is Tensor<int> ti) ti.Upload(d.ints ?? d.floats.Select(f => (int)f).ToArray());
                    else ((Tensor<float>)inputs[i]).Upload(d.floats ?? d.ints.Select(x => (float)x).ToArray());
                }
            }

            public List<OutputData> Download(bool keep)
            {
                var list = keep ? new List<OutputData>() : null;
                for (var i = 0; i < m_Model.outputs.Count; i++)
                {
                    var t = worker.PeekOutput(i);
                    float[] values;
                    if (t is Tensor<float> tf) values = tf.DownloadToArray();
                    else if (t is Tensor<int> ti) values = ti.DownloadToArray().Select(x => (float)x).ToArray();
                    else throw new InvalidOperationException($"unsupported output tensor type {t.GetType().Name}");
                    list?.Add(new OutputData { name = m_Model.outputs[i].name, shape = t.shape.ToArray(), values = values });
                }
                return list;
            }

            public void Dispose()
            {
                worker?.Dispose();
                foreach (var t in inputs) t.Dispose();
            }
        }

        /// <summary>Map model inputs to manifest inputs: by name when every name matches, otherwise by position.</summary>
        public static int[] MatchInputs(Model model, InputSet set)
        {
            if (model.inputs.Count != set.tensors.Count)
                throw new ArgumentException($"model has {model.inputs.Count} inputs but {set.tensors.Count} were provided");
            var byName = model.inputs.Select(mi => set.tensors.FindIndex(t => t.name == mi.name)).ToArray();
            return byName.All(i => i >= 0) && byName.Distinct().Count() == byName.Length
                ? byName
                : Enumerable.Range(0, model.inputs.Count).ToArray();
        }

        /// <summary>"Type: message @ frame1 | frame2 ..." so failures inside Sentis can be located from the JSON alone.</summary>
        public static string DescribeException(Exception e, int frames = 4)
        {
            var lines = (e.StackTrace ?? "").Split('\n')
                .Select(l => l.Trim())
                .Where(l => l.StartsWith("at "))
                .Take(frames)
                .Select(l => { var k = l.IndexOf(" [0x", StringComparison.Ordinal); return (k > 0 ? l.Substring(0, k) : l).Substring(3); });
            var head = $"{e.GetType().Name}: {e.Message}";
            var tail = string.Join(" | ", lines);
            return tail.Length > 0 ? $"{head} @ {tail}" : head;
        }

        public static InferenceResult Run(Model model, BackendType backend, InputSet set, BenchmarkConfig cfg)
        {
            var r = new InferenceResult { backend = backend.ToString(), inputTag = set.tag, memBefore = MemoryProbe.Snapshot() };
            if (backend != BackendType.CPU && !MemoryProbe.HasHardwareGpu)
            {
                r.ok = false;
                r.skipped = true;
                r.error = $"GPU unavailable: graphics device is '{SystemInfo.graphicsDeviceName}' ({SystemInfo.graphicsDeviceType}). Not measured.";
                return r;
            }
            Session s = null;
            try
            {
                s = new Session(model, backend, set);
                var t0 = Stopwatch.GetTimestamp();
                s.CreateWorker();
                r.workerCreateMs = Ms(Stopwatch.GetTimestamp() - t0);
                r.memAfterWorker = MemoryProbe.Snapshot();

                t0 = Stopwatch.GetTimestamp();
                s.worker.Schedule();
                r.outputs = s.Download(keep: true);
                r.firstInferenceMs = Ms(Stopwatch.GetTimestamp() - t0);

                var sched = new List<List<double>>();
                var resident = new List<List<double>>();
                var e2e = new List<List<double>>();
                var download = new List<List<double>>();
                long gcSched = 0, gcFull = 0;
                var nIter = 0;

                for (var trial = 0; trial < cfg.trials; trial++)
                {
                    if (trial > 0) s.CreateWorker(); // independent trial: fresh worker, same model / inputs
                    for (var w = 0; w < cfg.warmup; w++)
                    {
                        s.worker.Schedule();
                        s.Download(false);
                    }

                    var ls = new List<double>(cfg.iterations);
                    var lr = new List<double>(cfg.iterations);
                    var ld = new List<double>(cfg.iterations);
                    for (var i = 0; i < cfg.iterations; i++)
                    {
                        var g0 = MemoryProbe.AllocatedBytesInFrame();
                        var a = Stopwatch.GetTimestamp();
                        s.worker.Schedule();
                        var b = Stopwatch.GetTimestamp();
                        var g1 = MemoryProbe.AllocatedBytesInFrame();
                        s.Download(false);
                        var c = Stopwatch.GetTimestamp();
                        var g2 = MemoryProbe.AllocatedBytesInFrame();
                        s.Download(false);
                        var d = Stopwatch.GetTimestamp();
                        ls.Add(Ms(b - a));
                        lr.Add(Ms(c - a));
                        ld.Add(Ms(d - c));
                        gcSched += g1 - g0;
                        gcFull += g2 - g0;
                        nIter++;
                    }

                    var le = new List<double>(cfg.iterations);
                    for (var i = 0; i < cfg.iterations; i++)
                    {
                        var a = Stopwatch.GetTimestamp();
                        s.Upload();
                        s.worker.Schedule();
                        s.Download(false);
                        le.Add(Ms(Stopwatch.GetTimestamp() - a));
                    }
                    sched.Add(ls);
                    resident.Add(lr);
                    download.Add(ld);
                    e2e.Add(le);
                }

                r.schedule = Stats.Aggregate(sched);
                r.resident = Stats.Aggregate(resident);
                r.download = Stats.Aggregate(download);
                r.e2e = Stats.Aggregate(e2e);
                r.gcAllocBytesPerSchedule = nIter > 0 ? (double)gcSched / nIter : 0;
                r.gcAllocBytesPerInferenceWithDownload = nIter > 0 ? (double)gcFull / nIter : 0;
                r.gpu = Stats.Unavailable();
                r.gpuNote = backend == BackendType.GPUCompute ? "not measured in synchronous run" : "CPU backend";
                r.memAfterRun = MemoryProbe.Snapshot();
                r.ok = true;
            }
            catch (Exception e)
            {
                r.ok = false;
                r.error = DescribeException(e);
                r.memAfterRun = MemoryProbe.Snapshot();
            }
            finally
            {
                s?.Dispose();
            }
            return r;
        }

        /// <summary>
        /// Measure pure GPU execution time with timestamp queries: CommandBuffer.BeginSample(CustomSampler)
        /// around ScheduleWorker, read back with Recorder.gpuElapsedNanoseconds one frame later.
        /// Requires frames to advance (Player / PlayMode coroutine).
        /// </summary>
        public static IEnumerator MeasureGpu(Model model, InputSet set, int frames, Action<LatencyStats, string> done)
        {
            if (!SystemInfo.supportsGpuRecorder)
            {
                done(Stats.Unavailable(), "SystemInfo.supportsGpuRecorder == false");
                yield break;
            }
            Session s = null;
            CommandBuffer cb = null;
            var samples = new List<double>();
            string note;
            var sampler = CustomSampler.Create("UAIB.SentisGPU", true);
            var recorder = sampler.GetRecorder();
            try
            {
                s = new Session(model, BackendType.GPUCompute, set);
                s.CreateWorker();
                s.worker.Schedule();
                s.Download(false);
                cb = new CommandBuffer { name = "UAIB.SentisGPU" };
                cb.BeginSample(sampler);
                cb.ScheduleWorker(s.worker);
                cb.EndSample(sampler);
                recorder.enabled = true;
                note = "CommandBuffer + CustomSampler GPU recorder";
            }
            catch (Exception e)
            {
                s?.Dispose();
                cb?.Release();
                done(Stats.Unavailable(), $"setup failed: {DescribeException(e)}");
                yield break;
            }

            for (var f = 0; f < frames + 3; f++)
            {
                Graphics.ExecuteCommandBuffer(cb);
                yield return null;
                if (f < 3) continue; // recorder lags a few frames
                var ns = recorder.gpuElapsedNanoseconds;
                if (ns > 0) samples.Add(ns / 1e6);
            }
            recorder.enabled = false;
            cb.Release();
            s.Dispose();
            if (samples.Count == 0) done(Stats.Unavailable(), note + ": recorder returned 0");
            else done(Stats.Summarize(samples), note);
        }
    }

    public static class GraphDump
    {
        public static GraphInfo Describe(Model model)
        {
            var g = new GraphInfo { layerCount = model.layers.Count, constantCount = model.constants.Count, producer = model.ProducerName };
            foreach (var c in model.constants) g.constantBytes += c.lengthBytes;
            g.layerHistogram = model.layers.GroupBy(l => l.opName).Select(x => new OpCount { op = x.Key, count = x.Count() })
                .OrderByDescending(x => x.count).ThenBy(x => x.op).ToList();
            g.inputs = model.inputs.Select(i => $"{i.name}:{i.dataType}:{i.shape}").ToList();
            g.outputs = model.outputs.Select(o => o.name).ToList();
            return g;
        }
    }
}
