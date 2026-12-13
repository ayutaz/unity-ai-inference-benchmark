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
