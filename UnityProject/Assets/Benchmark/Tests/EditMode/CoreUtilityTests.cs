using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using NUnit.Framework;

namespace UAIB.Tests
{
    static class NpyTestUtil
    {
        public static byte[] Make(string descr, int[] shape, byte[] payload)
        {
            var shapeStr = shape.Length == 1 ? $"({shape[0]},)" : "(" + string.Join(", ", shape) + ")";
            var header = $"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shapeStr}, }}";
            var total = 10 + header.Length + 1;
            var pad = (64 - total % 64) % 64;
            header = header + new string(' ', pad) + "\n";
            using var ms = new MemoryStream();
            ms.WriteByte(0x93);
            ms.Write(Encoding.ASCII.GetBytes("NUMPY"));
            ms.WriteByte(1);
            ms.WriteByte(0);
            ms.Write(BitConverter.GetBytes((ushort)header.Length));
            ms.Write(Encoding.ASCII.GetBytes(header));
            ms.Write(payload);
            return ms.ToArray();
        }

        public static byte[] Floats(params float[] v) => v.SelectMany(BitConverter.GetBytes).ToArray();
    }

    public class NpyTests
    {
        [Test]
        public void ParsesFloat32()
        {
            var bytes = NpyTestUtil.Make("<f4", new[] { 2, 2 }, NpyTestUtil.Floats(1f, 2f, 3f, -4.5f));
            var a = Npy.Parse(bytes);
            CollectionAssert.AreEqual(new[] { 2, 2 }, a.shape);
            CollectionAssert.AreEqual(new[] { 1f, 2f, 3f, -4.5f }, a.ToFloat());
            Assert.AreEqual("<f4", a.dtype);
        }

        [Test]
        public void ParsesInt64AsInt32()
        {
            var payload = new long[] { 1, -2, 99 }.SelectMany(BitConverter.GetBytes).ToArray();
            var a = Npy.Parse(NpyTestUtil.Make("<i8", new[] { 3 }, payload));
            CollectionAssert.AreEqual(new[] { 1, -2, 99 }, a.ToInt());
            CollectionAssert.AreEqual(new[] { 1f, -2f, 99f }, a.ToFloat());
        }

        [Test]
        public void ParsesInt8AndUint8()
        {
            var i8 = Npy.Parse(NpyTestUtil.Make("|i1", new[] { 3 }, new byte[] { 0xFF, 0x7F, 0x00 }));
            CollectionAssert.AreEqual(new[] { -1, 127, 0 }, i8.ToInt());
            var u8 = Npy.Parse(NpyTestUtil.Make("|u1", new[] { 2 }, new byte[] { 0xFF, 0x01 }));
            CollectionAssert.AreEqual(new[] { 255, 1 }, u8.ToInt());
        }

        [Test]
        public void ScalarShapeHasOneElement()
        {
            var a = Npy.Parse(NpyTestUtil.Make("<f4", Array.Empty<int>(), NpyTestUtil.Floats(7f)));
            Assert.AreEqual(0, a.shape.Length);
            Assert.AreEqual(1, a.length);
        }

        [Test]
        public void RejectsFortranOrder()
        {
            var bytes = NpyTestUtil.Make("<f4", new[] { 1 }, NpyTestUtil.Floats(1f));
            var s = Encoding.ASCII.GetString(bytes).Replace("False", "True ");
            Assert.Throws<FormatException>(() => Npy.Parse(Encoding.ASCII.GetBytes(s)));
        }
    }

    public class StatsTests
    {
        [Test]
        public void PercentilesMatchNumpyLinear()
        {
            var s = Stats.Summarize(new double[] { 4, 1, 3, 2 });
            Assert.AreEqual(2.5, s.p50, 1e-12);
            Assert.AreEqual(3.85, s.p95, 1e-12);
            Assert.AreEqual(3.97, s.p99, 1e-12);
            Assert.AreEqual(2.5, s.mean, 1e-12);
            Assert.AreEqual(Math.Sqrt(5.0 / 3.0), s.std, 1e-12);
            Assert.AreEqual(1, s.min);
            Assert.AreEqual(4, s.max);
            Assert.AreEqual(4, s.n);
        }

        [Test]
        public void HundredAndOneSamples()
        {
            var xs = Enumerable.Range(0, 101).Select(i => (double)i).ToArray();
            var s = Stats.Summarize(xs);
            Assert.AreEqual(50, s.p50, 1e-12);
            Assert.AreEqual(95, s.p95, 1e-12);
            Assert.AreEqual(99, s.p99, 1e-12);
        }

        [Test]
        public void AggregatePoolsSamplesAndKeepsTrialMeans()
        {
            var agg = Stats.Aggregate(new List<List<double>> { new() { 1, 1, 1 }, new() { 3, 3, 3 } });
            Assert.AreEqual(2.0, agg.mean, 1e-12);
            Assert.AreEqual(6, agg.n);
            Assert.AreEqual(2, agg.nTrials);
            CollectionAssert.AreEqual(new[] { 1.0, 3.0 }, agg.trialMeans);
            Assert.AreEqual(Math.Sqrt(2.0), agg.trialMeanStd, 1e-12);
        }

        [Test]
        public void EmptyThrows() => Assert.Throws<ArgumentException>(() => Stats.Summarize(Array.Empty<double>()));
    }

    public class ErrorMetricsTests
    {
        [Test]
        public void KnownValues()
        {
            var e = ErrorMetrics.Compute(new[] { 1f, -1f, 2f, 0f }, new[] { 0f, 0f, 0f, 0f });
            Assert.AreEqual(1.0, e.mae, 1e-12);
            Assert.AreEqual(Math.Sqrt(1.5), e.rmse, 1e-12);
            Assert.AreEqual(2.0, e.maxAbs, 1e-12);
            Assert.IsFalse(e.hasNan);
        }

        [Test]
        public void SizeMismatchIsReportedNotThrown()
        {
            var e = ErrorMetrics.Compute(new[] { 1f }, new[] { 0f, 0f });
            Assert.IsFalse(e.comparable);
            StringAssert.Contains("size", e.note);
        }

        [Test]
        public void NanDetected()
        {
            var e = ErrorMetrics.Compute(new[] { float.NaN, 1f }, new[] { 0f, 1f });
            Assert.IsTrue(e.hasNan);
        }

        [Test]
        public void Top1()
        {
            var o = new[] { 0.2f, 0.7f, 0.1f, 0.1f, 0.8f, 0.1f };
            var r = new[] { 0.1f, 0.9f, 0.0f, 0.8f, 0.1f, 0.1f };
            Assert.AreEqual(0.5, ErrorMetrics.Top1Agreement(o, r, 3), 1e-12);
        }
    }

    public class ManifestTests
    {
        const string k_Json = @"{
  ""meta"": {""tracks"": {""pytorch"": {""torch"": ""2.9.1""}}},
  ""entries"": [{
    ""id"": ""pytorch/mlp/fp32_dynamic"", ""track"": ""pytorch"", ""model"": ""mlp"", ""variant"": ""fp32_dynamic"",
    ""format"": ""pt2"", ""precision"": ""fp32"", ""asset_path"": ""Assets/Models/pytorch/mlp/fp32_dynamic.pt2"",
    ""inputs"": [{""name"": ""x"", ""shape"": [1, 64], ""dtype"": ""float32"", ""file"": ""pytorch/mlp/inputs/x_b1.npy"", ""quant_scale"": 0.0, ""quant_zero_point"": 0}],
    ""outputs"": [{""name"": ""logits"", ""shape"": [1, 10], ""dtype"": ""float32"", ""file"": """", ""quant_scale"": 0.0, ""quant_zero_point"": 0}],
    ""references"": [{""runtime"": ""pytorch"", ""files"": [""pytorch/mlp/refs/pytorch_b1_0.npy""]}],
    ""dynamic"": true,
    ""extra_input_sets"": [{""tag"": ""b4"", ""inputs"": [{""name"": ""x"", ""shape"": [4, 64], ""dtype"": ""float32"", ""file"": ""f.npy"", ""quant_scale"": 0.0, ""quant_zero_point"": 0}],
                           ""references"": [{""runtime"": ""pytorch"", ""files"": [""r.npy""]}]}],
    ""signature"": """", ""category"": ""model"", ""task"": ""classification"", ""notes"": """",
    ""export_ok"": true, ""export_error"": """", ""convert_time_s"": 0.5, ""file_size_bytes"": 1234,
    ""source_ops"": [""torch.ops.aten.addmm.default""], ""tags"": []
  }]
}";

        [Test]
        public void ParsesEntries()
        {
            var m = BenchManifest.FromJson(k_Json);
            Assert.AreEqual(1, m.entries.Count);
            var e = m.entries[0];
            Assert.AreEqual("pytorch/mlp/fp32_dynamic", e.id);
            CollectionAssert.AreEqual(new[] { 1, 64 }, e.inputs[0].shape);
            Assert.AreEqual("pytorch", e.references[0].runtime);
            Assert.AreEqual("b4", e.extra_input_sets[0].tag);
            CollectionAssert.AreEqual(new[] { 4, 64 }, e.extra_input_sets[0].inputs[0].shape);
            Assert.AreEqual(1234, e.file_size_bytes);
            Assert.IsTrue(e.dynamic);
        }

        [Test]
        public void ReferenceLookupByRuntime()
        {
            var e = BenchManifest.FromJson(k_Json).entries[0];
            CollectionAssert.AreEqual(new[] { "pytorch/mlp/refs/pytorch_b1_0.npy" }, e.ReferenceFiles("pytorch"));
            Assert.IsNull(e.ReferenceFiles("onnxruntime"));
        }
    }

    public class CliArgsTests
    {
        [Test]
        public void ParsesKeyValues()
        {
            var a = CliArgs.Parse(new[] { "Unity.exe", "-batchmode", "-uaibFilter", "pytorch/mlp", "-uaibIters", "7" });
            Assert.AreEqual("pytorch/mlp", a.Get("uaibFilter"));
            Assert.AreEqual(7, a.GetInt("uaibIters", 100));
            Assert.AreEqual(100, a.GetInt("uaibWarmup", 100));
            Assert.IsTrue(a.Has("batchmode"));
        }
    }
}
