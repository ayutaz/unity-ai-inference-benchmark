using System.Collections;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.TestTools;

namespace UAIB.Tests
{
    public class PlayModeBenchmarkTests
    {
        static Model MakeModel()
        {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new TensorShape(1, 3, 64, 64), "x");
            var w = Functional.Constant(new TensorShape(8, 3, 3, 3), new float[8 * 3 * 3 * 3]);
            var y = Functional.Relu(Functional.Conv2D(x, w, null, padding: 1));
            return graph.Compile(y);
        }

        static InputSet Inputs() => new()
        {
            tag = "b1",
            tensors = { new InputData { name = "x", shape = new[] { 1, 3, 64, 64 }, floats = new float[3 * 64 * 64] } },
        };

        [UnityTest]
        public IEnumerator GpuTimerReportsPositiveDuration()
        {
            if (!MemoryProbe.HasHardwareGpu) Assert.Ignore($"no hardware GPU: {SystemInfo.graphicsDeviceName}");
            if (!SystemInfo.supportsGpuRecorder) Assert.Ignore("GPU recorder unsupported");
            LatencyStats stats = null;
            string note = null;
            yield return BenchmarkRunner.MeasureGpu(MakeModel(), Inputs(), 20, (s, n) => { stats = s; note = n; });
            Assert.IsNotNull(stats);
            Assert.IsTrue(stats.available, note);
            Assert.Greater(stats.p50, 0, note);
        }

        [UnityTest]
        public IEnumerator RunnerWorksInPlayMode()
        {
            yield return null;
            var r = BenchmarkRunner.Run(MakeModel(), BackendType.CPU, Inputs(), new BenchmarkConfig { warmup = 1, iterations = 3, trials = 1 });
            Assert.IsTrue(r.ok, r.error);
            Assert.AreEqual(8 * 64 * 64, r.outputs[0].values.Length);
            Assert.Greater(r.resident.p50, 0);
        }
    }
}
