using Unity.InferenceEngine;
using UnityEngine;

namespace UAIB.Samples
{
    /// <summary>
    /// Minimal example used in the articles: the same code runs a .pt2, .tflite or .onnx ModelAsset.
    /// Drag any imported model into <see cref="modelAsset"/>; the input is filled with zeros of the model's input shape.
    /// </summary>
    public class MinimalInference : MonoBehaviour
    {
        public ModelAsset modelAsset;
        public BackendType backend = BackendType.GPUCompute;

        void Start()
        {
            var model = ModelLoader.Load(modelAsset);                 // .pt2 / .tflite / .onnx are all ModelAsset
            var shape = model.inputs[0].shape.ToTensorShape();        // static shapes only (dynamic dims need a value)
            using var input = new Tensor<float>(shape);               // zero-filled
            using var worker = new Worker(model, backend);

            worker.Schedule(input);
            var output = worker.PeekOutput() as Tensor<float>;        // owned by the worker
            var values = output.DownloadToArray();                    // blocks until the GPU work is done
            Debug.Log($"{modelAsset.name}: output {output.shape}, first = {values[0]}");
        }
    }
}
