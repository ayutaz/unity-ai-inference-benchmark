using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;

namespace UAIB.Tests
{
    public class BenchmarkRunnerTests
    {
        static Model MakeModel()
        {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new TensorShape(1, 4), "x");
            var y = Functional.Relu(x * 2f);
            return graph.Compile(y);
        }

        static InputSet MakeInputs() => new InputSet
        {
            tag = "b1",
            tensors = { new InputData { name = "x", shape = new[] { 1, 4 }, isInt = false, floats = new[] { -1f, 0.5f, 2f, -3f } } }
        };

        static readonly BenchmarkConfig k_Small = new() { warmup = 2, iterations = 5, trials = 2 };

        [TestCase(BackendType.CPU)]
        [TestCase(BackendType.GPUCompute)]
        public void RunsAndReturnsCorrectOutput(BackendType backend)
        {
            if (backend == BackendType.GPUCompute && !MemoryProbe.HasHardwareGpu)
                Assert.Ignore($"no hardware GPU: {SystemInfo.graphicsDeviceName}");

            var r = BenchmarkRunner.Run(MakeModel(), backend, MakeInputs(), k_Small);
            Assert.IsTrue(r.ok, r.error);
            CollectionAssert.AreEqual(new[] { 0f, 1f, 4f, 0f }, r.outputs[0].values);
            CollectionAssert.AreEqual(new[] { 1, 4 }, r.outputs[0].shape);
            Assert.AreEqual(10, r.resident.n);
            Assert.AreEqual(10, r.e2e.n);
            Assert.AreEqual(10, r.schedule.n);
            Assert.AreEqual(2, r.resident.nTrials);
            Assert.Greater(r.firstInferenceMs, 0);
            Assert.Greater(r.resident.mean, 0);
            Assert.GreaterOrEqual(r.gcAllocBytesPerSchedule, 0);
            Assert.GreaterOrEqual(r.gcAllocBytesPerInferenceWithDownload, r.gcAllocBytesPerSchedule);
            Assert.AreEqual(10, r.download.n);
        }

        [Test]
        public void GpuBackendOnSoftwareRasterizerIsSkippedNotMeasured()
        {
            if (MemoryProbe.HasHardwareGpu) Assert.Ignore("hardware GPU present");
            var r = BenchmarkRunner.Run(MakeModel(), BackendType.GPUCompute, MakeInputs(), k_Small);
            Assert.IsFalse(r.ok);
            Assert.IsTrue(r.skipped);
            StringAssert.Contains("GPU unavailable", r.error);
        }

        [Test]
        public void FailureIsCapturedNotThrown()
        {
            var bad = new InputSet { tag = "bad", tensors = { new InputData { name = "x", shape = new[] { 1, 5 }, floats = new float[5] } } };
            var r = BenchmarkRunner.Run(MakeModel(), BackendType.CPU, bad, k_Small);
            Assert.IsFalse(r.ok);
            Assert.IsNotEmpty(r.error);
            StringAssert.Contains(" @ ", r.error, "first stack frames are kept for diagnosis");
        }

        [Test]
        public void DescribeExceptionKeepsTypeMessageAndFrames()
        {
            try { throw new System.InvalidOperationException("boom"); }
            catch (System.Exception e)
            {
                var s = BenchmarkRunner.DescribeException(e, 3);
                StringAssert.StartsWith("InvalidOperationException: boom @ ", s);
                StringAssert.Contains(nameof(DescribeExceptionKeepsTypeMessageAndFrames), s);
            }
        }

        static Model MatMulModel()
        {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new TensorShape(1, 64), "x");
            var w = new float[64 * 32];
            for (var i = 0; i < w.Length; i++) w[i] = Mathf.Sin(i * 0.37f) * 0.5f;
            return graph.Compile(Functional.MatMul(x, Functional.Constant(new TensorShape(64, 32), w)));
        }

        static long Bytes(Model m) { using var s = new System.IO.MemoryStream(); ModelWriter.Save(s, m); return s.Length; }

        static Model RoundTrip(Model m)
        {
            using var s = new System.IO.MemoryStream();
            ModelWriter.Save(s, m);
            s.Position = 0;
            return ModelLoader.Load(s);
        }

        static readonly InputSet k_MatIn = new() { tag = "b1", tensors = { new InputData { name = "x", shape = new[] { 1, 64 }, floats = Enumerable.Range(0, 64).Select(i => Mathf.Cos(i)).ToArray() } } };

        [TestCase("Float16")]
        [TestCase("Uint8")]
        public void SentisQuantizationKeepsOutputsCloseAndShrinksWeights(string type)
        {
            var reference = BenchmarkRunner.Run(MatMulModel(), BackendType.CPU, k_MatIn, k_Small).outputs[0].values;
            var model = MatMulModel();
            var fp32Bytes = Bytes(model);
            var ms = ModelSuite.ApplyQuantization(ref model, type);
            Assert.GreaterOrEqual(ms, 0);
            Assert.Less(Bytes(model), fp32Bytes * (type == "Uint8" ? 0.4 : 0.7));
            var q = BenchmarkRunner.Run(model, BackendType.CPU, k_MatIn, k_Small);
            Assert.IsTrue(q.ok, q.error);
            var e = ErrorMetrics.Compute(q.outputs[0].values, reference);
            Assert.Less(e.maxAbs, 0.05 * e.refAbsMax);
        }

        /// <summary>Records a Sentis 2.6.1 behaviour: QuantizeWeights output must be serialized and reloaded before use.
        /// If this starts failing, Sentis fixed it and ApplyQuantization's round trip can be dropped.</summary>
        [TestCase("Float16")]
        [TestCase("Uint8")]
        public void InMemoryQuantizedModelCannotRunWithoutRoundTrip(string type)
        {
            var model = MatMulModel();
            ModelQuantizer.QuantizeWeights((QuantizationType)System.Enum.Parse(typeof(QuantizationType), type), ref model);
            var q = BenchmarkRunner.Run(model, BackendType.CPU, k_MatIn, k_Small);
            Assert.IsFalse(q.ok);
            var q2 = BenchmarkRunner.Run(RoundTrip(model), BackendType.CPU, k_MatIn, k_Small);
            Assert.IsTrue(q2.ok, q2.error);
        }

        [Test]
        public void NoQuantizationRequestedReturnsMinusOne()
        {
            var model = MatMulModel();
            Assert.AreEqual(-1, ModelSuite.ApplyQuantization(ref model, ""));
            Assert.AreEqual(-1, ModelSuite.ApplyQuantization(ref model, null));
        }

        [Test]
        public void GraphDumpCountsLayers()
        {
            var g = GraphDump.Describe(MakeModel());
            Assert.Greater(g.layerCount, 0);
            Assert.IsTrue(g.layerHistogram.Any(h => h.op == "Relu"), string.Join(",", g.layerHistogram.Select(h => h.op)));
            Assert.AreEqual(1, g.inputs.Count);
            StringAssert.Contains("x", g.inputs[0]);
        }
    }

    public class MemoryProbeTests
    {
        [Test]
        public void AllocatedBytesCounterSeesManagedAllocation()
        {
            var before = MemoryProbe.AllocatedBytesInFrame();
            var junk = new byte[1 << 20];
            var after = MemoryProbe.AllocatedBytesInFrame();
            Assert.GreaterOrEqual(after - before, junk.Length);
        }

        [Test]
        public void ProcessPrivateBytesIsPositive() => Assert.Greater(MemoryProbe.ProcessPrivateBytes(), 0);

        [Test]
        public void GpuLocalMemoryUsageIsReportedOnD3D()
        {
            var api = SystemInfo.graphicsDeviceType;
            if (api != UnityEngine.Rendering.GraphicsDeviceType.Direct3D12 && api != UnityEngine.Rendering.GraphicsDeviceType.Direct3D11)
                Assert.Ignore($"not D3D: {api}");
            if (!MemoryProbe.HasHardwareGpu)
                Assert.Ignore($"software rasterizer: {SystemInfo.graphicsDeviceName}");
            var snap = MemoryProbe.Snapshot();
            Assert.Greater(snap.vramLocalBytes, 0, snap.vramNote);
        }
    }
}
