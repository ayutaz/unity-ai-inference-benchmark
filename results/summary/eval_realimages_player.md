# Real-image evaluation (player)

Imagenette val: Top-1 vs labels, Top-1 agreement and max abs error vs references.

| id | backend | status | count | top1_acc | top1_agree_pytorch | top1_agree_keras | top1_agree_litert | maxabs_pytorch | maxabs_keras | maxabs_litert | error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| litert/efficientnet_lite0/dynamic_range |  | failed | - | - | - | - | - | - | - | - | not imported (not in registry) |
| litert/efficientnet_lite0/fp16 | CPU | ok | 100 | - | - | 0.98 | 1 | - | 0.0113 | 1.04e-05 | - |
| litert/efficientnet_lite0/fp32 | CPU | ok | 100 | - | - | 1 | 1 | - | 1.08e-05 | 1.08e-05 | - |
| litert/efficientnet_lite0/fp32+sentis_fp16 | CPU | ok | 100 | - | - | 0.98 | 0.98 | - | 0.0113 | 0.0113 | - |
| litert/efficientnet_lite0/fp32+sentis_uint8 | CPU | ok | 100 | - | - | 0.83 | 0.83 | - | 0.1872 | 0.1872 | - |
| litert/efficientnet_lite0/int8_float_io |  | failed | - | - | - | - | - | - | - | - | not imported (not in registry) |
| litert/efficientnet_lite0/onnx_fp32 | CPU | ok | 100 | - | - | 1 | - | - | 9.03e-06 | - | - |
| litert/mobilenet_v2/dynamic_range |  | failed | - | - | - | - | - | - | - | - | not imported (not in registry) |
| litert/mobilenet_v2/fp16 | CPU | ok | 100 | 0.72 | - | 1 | 1 | - | 0.0279 | 4.62e-06 | - |
| litert/mobilenet_v2/fp32 | CPU | ok | 100 | 0.72 | - | 1 | 1 | - | 8.55e-06 | 6.14e-06 | - |
| litert/mobilenet_v2/fp32+sentis_fp16 | CPU | ok | 100 | 0.72 | - | 1 | 1 | - | 0.028 | 0.028 | - |
| litert/mobilenet_v2/fp32+sentis_uint8 | CPU | ok | 100 | 0.01 | - | 0.01 | 0.01 | - | 0.9826 | 0.9826 | - |
| litert/mobilenet_v2/int8_float_io |  | failed | - | - | - | - | - | - | - | - | not imported (not in registry) |
| litert/mobilenet_v2/onnx_fp32 | CPU | ok | 100 | 0.72 | - | 1 | - | - | 4.92e-06 | - | - |
| litert/mobilenet_v3_small/dynamic_range | CPU | failed | - | - | - | - | - | - | - | - | NullReferenceException: Object reference not set to an instance of an object. @ Unity.InferenceEngine.Layers.Conv.Execute (Unity.InferenceEngine.ExecutionContext ctx) \| Unity.InferenceEngine.Worker.Schedule () \| UAIB.EvalRunner.RunSamples (Unity.InferenceEngine.Model model, Unity.InferenceEngine.BackendType backend, System.Single[] stacked, System.Int32[] shape, System.Int32[]& outShape) \| UAIB.EvalRunner.Run (UAIB.EntryJson e, Unity.InferenceEngine.Model model, Unity.InferenceEngine.BackendType backend, System.String dataRoot, System.String outputsDir) |
| litert/mobilenet_v3_small/fp16 | CPU | ok | 100 | 0.74 | - | 1 | 1 | - | 0.0166 | 8.23e-06 | - |
| litert/mobilenet_v3_small/fp32 | CPU | ok | 100 | 0.74 | - | 1 | 1 | - | 6.26e-06 | 6.08e-06 | - |
| litert/mobilenet_v3_small/fp32+sentis_fp16 | CPU | ok | 100 | 0.74 | - | 1 | 1 | - | 0.0181 | 0.0181 | - |
| litert/mobilenet_v3_small/fp32+sentis_uint8 | CPU | ok | 100 | 0 | - | 0 | 0 | - | 0.9993 | 0.9993 | - |
| litert/mobilenet_v3_small/int8_float_io |  | failed | - | - | - | - | - | - | - | - | not imported (not in registry) |
| litert/mobilenet_v3_small/onnx_fp32 | CPU | ok | 100 | 0.74 | - | 1 | - | - | 3.78e-06 | - | - |
| pytorch/mobilenet_v3_small/bf16 | CPU | ok | 100 | 0.7 | 0.96 | - | - | 2.158 | - | - | - |
| pytorch/mobilenet_v3_small/fp16 | CPU | ok | 100 | 0.7 | 1 | - | - | 0.191 | - | - | - |
| pytorch/mobilenet_v3_small/fp32_dynamic |  | failed | - | - | - | - | - | - | - | - | not imported (not in registry) |
| pytorch/mobilenet_v3_small/fp32_dynamic_nosym | CPU | ok | 100 | 0.7 | 1 | - | - | 4.29e-05 | - | - | - |
| pytorch/mobilenet_v3_small/fp32_static | CPU | ok | 100 | 0.7 | 1 | - | - | 4.20e-05 | - | - | - |
| pytorch/mobilenet_v3_small/fp32_static+sentis_fp16 | CPU | ok | 100 | 0.7 | 1 | - | - | 0.2782 | - | - | - |
| pytorch/mobilenet_v3_small/fp32_static+sentis_uint8 | CPU | ok | 100 | 0.01 | 0.01 | - | - | 24.37 | - | - | - |
| pytorch/mobilenet_v3_small/onnx_fp32 | CPU | ok | 100 | 0.7 | 1 | - | - | 5.76e-05 | - | - | - |
| pytorch/mobilenet_v3_small/onnx_fp32_dynamic | CPU | ok | 100 | 0.7 | 1 | - | - | 5.76e-05 | - | - | - |
| pytorch/resnet18/bf16 | CPU | ok | 100 | 0.72 | 1 | - | - | 0.2374 | - | - | - |
| pytorch/resnet18/fp16 | CPU | ok | 100 | 0.72 | 1 | - | - | 0.0286 | - | - | - |
| pytorch/resnet18/fp32_dynamic |  | failed | - | - | - | - | - | - | - | - | not imported (not in registry) |
| pytorch/resnet18/fp32_dynamic_nosym | CPU | ok | 100 | 0.72 | 1 | - | - | 2.67e-05 | - | - | - |
| pytorch/resnet18/fp32_static | CPU | ok | 100 | 0.72 | 1 | - | - | 2.48e-05 | - | - | - |
| pytorch/resnet18/fp32_static+sentis_fp16 | CPU | ok | 100 | 0.72 | 1 | - | - | 0.017 | - | - | - |
| pytorch/resnet18/fp32_static+sentis_uint8 | CPU | ok | 100 | 0.7 | 0.95 | - | - | 1.33 | - | - | - |
| pytorch/resnet18/onnx_fp32 | CPU | ok | 100 | 0.72 | 1 | - | - | 2.48e-05 | - | - | - |
| pytorch/resnet18/onnx_fp32_dynamic | CPU | ok | 100 | 0.72 | 1 | - | - | 2.48e-05 | - | - | - |

## References (Top-1 vs labels)

| track | model | runtime | variant | count | top1_acc |
|---|---|---|---|---|---|
| litert | mobilenet_v2 | keras |  | 100 | 0.72 |
| litert | mobilenet_v2 | litert | dynamic_range | 100 | 0.7 |
| litert | mobilenet_v2 | litert | fp16 | 100 | 0.72 |
| litert | mobilenet_v2 | litert | fp32 | 100 | 0.72 |
| litert | mobilenet_v2 | litert | int8_float_io | 100 | 0.7 |
| litert | mobilenet_v3_small | keras |  | 100 | 0.74 |
| litert | mobilenet_v3_small | litert | dynamic_range | 100 | 0.7 |
| litert | mobilenet_v3_small | litert | fp16 | 100 | 0.74 |
| litert | mobilenet_v3_small | litert | fp32 | 100 | 0.74 |
| litert | mobilenet_v3_small | litert | int8_float_io | 100 | 0.28 |
| pytorch | mobilenet_v3_small | pytorch |  | 100 | 0.7 |
| pytorch | resnet18 | pytorch |  | 100 | 0.72 |
