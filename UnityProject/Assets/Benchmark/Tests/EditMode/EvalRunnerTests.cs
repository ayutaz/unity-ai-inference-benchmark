using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;

namespace UAIB.Tests
{
    public class EvalRunnerTests
    {
        static Model MatMulModel()
        {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new TensorShape(1, 8), "x");
            var w = new float[8 * 5];
            for (var i = 0; i < w.Length; i++) w[i] = Mathf.Sin(i * 0.37f);
            return graph.Compile(Functional.MatMul(x, Functional.Constant(new TensorShape(8, 5), w)));
        }

        static float[] RunOne(Model model, float[] x)
        {
            using var worker = new Worker(model, BackendType.CPU);
            using var t = new Tensor<float>(new TensorShape(1, 8), x);
            worker.Schedule(t);
            return (worker.PeekOutput() as Tensor<float>)!.DownloadToArray();
        }

        [Test]
        public void RunSamplesRunsEachRowAsBatchOne()
        {
            var model = MatMulModel();
            const int n = 3;
            var stacked = Enumerable.Range(0, n * 8).Select(i => Mathf.Cos(i * 0.11f)).ToArray();

            var outputs = EvalRunner.RunSamples(model, BackendType.CPU, stacked, new[] { n, 8 }, out var outShape);

            Assert.That(outShape, Is.EqualTo(new[] { n, 5 }));
            Assert.That(outputs.Length, Is.EqualTo(n * 5));
            for (var i = 0; i < n; i++)
            {
                var expected = RunOne(model, stacked.Skip(i * 8).Take(8).ToArray());
                Assert.That(outputs.Skip(i * 5).Take(5).ToArray(), Is.EqualTo(expected).Within(1e-6f), $"sample {i}");
            }
        }

        [Test]
        public void EvalSetIsReadFromTheManifestAndOptional()
        {
            const string json = @"{""entries"":[
              {""id"":""pytorch/m/a"",""eval_set"":{""tag"":""imagenette"",""count"":2,
                ""input"":{""name"":""image"",""shape"":[2,3,4,4],""dtype"":""float32"",""file"":""realimages/x.npy""},
                ""labels_file"":""realimages/labels.npy"",
                ""references"":[{""runtime"":""pytorch"",""files"":[""pytorch/m/eval_pytorch.npy""]}]}},
              {""id"":""pytorch/m/b""}]}";
            var m = BenchManifest.FromJson(json);

            var a = m.entries[0].eval_set;
            Assert.That(a.IsSet, Is.True);
            Assert.That(a.count, Is.EqualTo(2));
            Assert.That(a.input.file, Is.EqualTo("realimages/x.npy"));
            Assert.That(a.references.Single().runtime, Is.EqualTo("pytorch"));
            Assert.That(m.entries[1].eval_set == null || !m.entries[1].eval_set.IsSet, Is.True);
        }
    }
}
