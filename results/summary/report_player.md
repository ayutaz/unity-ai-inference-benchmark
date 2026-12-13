# Unity player results

- import ok: 0/0
- CPU inference ok: 105/107
- GPUCompute inference ok: 0/0 (skipped 107)

## litert

### status (CPU, batch 1)

| model | dynamic_range | fp16 | fp32 | fp32+sentis_fp16 | fp32+sentis_uint8 | int8_float_io | int8_int8_io | onnx_fp32 |
|---|---|---|---|---|---|---|---|---|
| cnn | ⚠️ CPU failed | ✅ | ✅ | ✅ | ✅ | not in build | not in build | ✅ |
| efficientnet_lite0 | not in build | ✅ | ✅ | ✅ | ✅ | not in build | not in build | ✅ |
| linear_relu | ✅ | ✅ | ✅ | ✅ | ✅ | not in build | not in build | ✅ |
| mlp | not in build | ✅ | ✅ | ✅ | ✅ | not in build | not in build | ✅ |
| mobilenet_v2 | not in build | ✅ | ✅ | ✅ | ✅ | not in build | not in build | ✅ |
| mobilenet_v3_small | ⚠️ CPU failed | ✅ | ✅ | ✅ | ✅ | not in build | not in build | ✅ |

### details

| id | import | import_ms | load_ms | layers | sentis_MB | cpu | cpu_p50_ms | cpu_e2e_p50_ms | gpu | gpu_p50_ms | maxabs_vs_keras | top1 | maxabs_vs_litert |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| litert/cnn/dynamic_range | - | - | 0.3923 | 9 | 0.0954 | failed | - | - | skipped | - | - | - | - |
| litert/cnn/fp16 | - | - | 0.4203 | 9 | 0.0954 | ok | 0.269 | 0.2691 | skipped | - | 1.68e-04 | 1 | 1.79e-07 |
| litert/cnn/fp32 | - | - | 0.268 | 9 | 0.0954 | ok | 0.2903 | 0.2961 | skipped | - | 1.49e-07 | 1 | 1.19e-07 |
| litert/cnn/fp32+sentis_fp16 | - | - | 0.2694 | 16 | 0.0502 | ok | 0.3362 | 0.3429 | skipped | - | 1.66e-04 | 1 | 1.66e-04 |
| litert/cnn/fp32+sentis_uint8 | - | - | 0.3306 | 16 | 0.0273 | ok | 0.343 | 0.3503 | skipped | - | 0.0056 | 1 | 0.0056 |
| litert/cnn/int8_float_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/cnn/int8_int8_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/cnn/onnx_fp32 | - | - | 0.316 | 9 | 0.0954 | ok | 0.2882 | 0.295 | skipped | - | 1.19e-07 | 1 | - |
| litert/efficientnet_lite0/dynamic_range | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/efficientnet_lite0/fp16 | - | - | 16.24 | 95 | 17.69 | ok | 17.35 | 18.31 | skipped | - | 0.0136 | 1 | 9.78e-06 |
| litert/efficientnet_lite0/fp32 | - | - | 12.35 | 95 | 17.69 | ok | 17.52 | 17.04 | skipped | - | 9.80e-06 | 1 | 9.18e-06 |
| litert/efficientnet_lite0/fp32+sentis_fp16 | - | - | 14.08 | 194 | 8.871 | ok | 22.01 | 22.03 | skipped | - | 0.0136 | 1 | 0.0136 |
| litert/efficientnet_lite0/fp32+sentis_uint8 | - | - | 7.106 | 194 | 4.458 | ok | 20.34 | 20.69 | skipped | - | 0.2351 | 1 | 0.2351 |
| litert/efficientnet_lite0/int8_float_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/efficientnet_lite0/int8_int8_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/efficientnet_lite0/onnx_fp32 | - | - | 10.13 | 127 | 17.73 | ok | 18.29 | 18.26 | skipped | - | 8.12e-06 | 1 | - |
| litert/linear_relu/dynamic_range | - | - | 0.0501 | 2 | 0.0012 | ok | 0.018 | 0.019 | skipped | - | 0 | - | 0 |
| litert/linear_relu/fp16 | - | - | 0.0455 | 2 | 0.0012 | ok | 0.0167 | 0.019 | skipped | - | 3.27e-04 | - | 0 |
| litert/linear_relu/fp32 | - | - | 0.0438 | 2 | 0.0012 | ok | 0.0214 | 0.0227 | skipped | - | 0 | - | 0 |
| litert/linear_relu/fp32+sentis_fp16 | - | - | 0.0338 | 3 | 0.0011 | ok | 0.041 | 0.041 | skipped | - | 3.27e-04 | - | 3.27e-04 |
| litert/linear_relu/fp32+sentis_uint8 | - | - | 0.04 | 3 | 9.96e-04 | ok | 0.039 | 0.0367 | skipped | - | 0.0088 | - | 0.0088 |
| litert/linear_relu/int8_float_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/linear_relu/int8_int8_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/linear_relu/onnx_fp32 | - | - | 0.0287 | 2 | 0.0012 | ok | 0.0158 | 0.015 | skipped | - | 0 | - | - |
| litert/mlp/dynamic_range | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mlp/fp16 | - | - | 0.1063 | 5 | 0.0997 | ok | 0.0587 | 0.0611 | skipped | - | 4.48e-04 | 1 | 0 |
| litert/mlp/fp32 | - | - | 0.0929 | 5 | 0.0997 | ok | 0.0636 | 0.0678 | skipped | - | 0 | 1 | 0 |
| litert/mlp/fp32+sentis_fp16 | - | - | 0.1107 | 8 | 0.0508 | ok | 0.1529 | 0.1591 | skipped | - | 4.48e-04 | 1 | 4.48e-04 |
| litert/mlp/fp32+sentis_uint8 | - | - | 0.1238 | 8 | 0.0263 | ok | 0.1332 | 0.1312 | skipped | - | 0.0067 | 1 | 0.0067 |
| litert/mlp/int8_float_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mlp/int8_int8_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mlp/onnx_fp32 | - | - | 0.0852 | 5 | 0.0998 | ok | 0.0602 | 0.0612 | skipped | - | 0 | 1 | - |
| litert/mobilenet_v2/dynamic_range | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mobilenet_v2/fp16 | - | - | 8.407 | 102 | 13.33 | ok | 17.26 | 18.87 | skipped | - | 9.03e-04 | 1 | 1.55e-06 |
| litert/mobilenet_v2/fp32 | - | - | 14.53 | 102 | 13.33 | ok | 18.13 | 19.66 | skipped | - | 5.74e-07 | 1 | 6.03e-07 |
| litert/mobilenet_v2/fp32+sentis_fp16 | - | - | 9.451 | 208 | 6.695 | ok | 22.59 | 22.67 | skipped | - | 0.0011 | 1 | 0.0011 |
| litert/mobilenet_v2/fp32+sentis_uint8 | - | - | 12.5 | 208 | 3.372 | ok | 24.17 | 25.1 | skipped | - | 0.1741 | 1 | 0.1741 |
| litert/mobilenet_v2/int8_float_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mobilenet_v2/int8_int8_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mobilenet_v2/onnx_fp32 | - | - | 13.58 | 140 | 13.37 | ok | 26.29 | 26.58 | skipped | - | 1.16e-06 | 1 | - |
| litert/mobilenet_v3_small/dynamic_range | - | - | 10.35 | 120 | 9.711 | failed | - | - | skipped | - | - | - | - |
| litert/mobilenet_v3_small/fp16 | - | - | 7.745 | 120 | 9.711 | ok | 7.453 | 8.062 | skipped | - | 0.0025 | 0 | 2.76e-07 |
| litert/mobilenet_v3_small/fp32 | - | - | 11.62 | 120 | 9.711 | ok | 6.431 | 6.774 | skipped | - | 5.07e-07 | 1 | 3.35e-07 |
| litert/mobilenet_v3_small/fp32+sentis_fp16 | - | - | 9.541 | 228 | 4.886 | ok | 10.45 | 9.724 | skipped | - | 0.0019 | 0 | 0.0019 |
| litert/mobilenet_v3_small/fp32+sentis_uint8 | - | - | 7.792 | 228 | 2.47 | ok | 8.734 | 9.268 | skipped | - | 0.1306 | 0 | 0.1306 |
| litert/mobilenet_v3_small/int8_float_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mobilenet_v3_small/int8_int8_io | - | - | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mobilenet_v3_small/onnx_fp32 | - | - | 10.32 | 205 | 9.736 | ok | 11.3 | 11.21 | skipped | - | 6.18e-07 | 1 | - |
| litert/signature_model/classify | - | - | 0.0456 | 3 | 0.0016 | ok | 0.0376 | 0.0437 | skipped | - | - | - | 2.98e-08 |
| litert/signature_model/default | - | - | 0.0684 | 3 | 0.0016 | ok | 0.0376 | 0.0426 | skipped | - | - | - | 2.98e-08 |
| litert/signature_model/embed | - | - | 0.0294 | 0 | 9.19e-04 | ok | 0.0017 | 0.0018 | skipped | - | - | - | - |

### graph structure (Sentis layers after import)

| id | layer_count | constant_bytes | top_ops |
|---|---|---|---|
| litert/cnn/dynamic_range | 9 | 96904 | Conv:3 MaxPool:2 Transpose:2 MatMul:1 ReduceMean:1 |
| litert/cnn/fp16 | 9 | 96904 | Conv:3 MaxPool:2 Transpose:2 MatMul:1 ReduceMean:1 |
| litert/cnn/fp32 | 9 | 96904 | Conv:3 MaxPool:2 Transpose:2 MatMul:1 ReduceMean:1 |
| litert/cnn/onnx_fp32 | 9 | 96904 | Conv:3 MaxPool:2 GlobalAveragePool:1 MatMul:1 Squeeze:1 Transpose:1 |
| litert/efficientnet_lite0/fp16 | 95 | 18520008 | Conv:49 Relu6:33 Add:9 Transpose:2 MatMul:1 ReduceMean:1 |
| litert/efficientnet_lite0/fp32 | 95 | 18520008 | Conv:49 Relu6:33 Add:9 Transpose:2 MatMul:1 ReduceMean:1 |
| litert/efficientnet_lite0/onnx_fp32 | 127 | 18555856 | Conv:49 Clip:33 Add:25 Mul:16 GlobalAveragePool:1 MatMul:1 Squeeze:1 Transpose:1 |
| litert/linear_relu/dynamic_range | 2 | 512 | MatMul:1 Relu:1 |
| litert/linear_relu/fp16 | 2 | 512 | MatMul:1 Relu:1 |
| litert/linear_relu/fp32 | 2 | 512 | MatMul:1 Relu:1 |
| litert/linear_relu/onnx_fp32 | 2 | 512 | MatMul:1 Relu:1 |
| litert/mlp/fp16 | 5 | 103424 | MatMul:3 Relu:2 |
| litert/mlp/fp32 | 5 | 103424 | MatMul:3 Relu:2 |
| litert/mlp/onnx_fp32 | 5 | 103424 | MatMul:3 Relu:2 |
| litert/mobilenet_v2/fp16 | 102 | 13951272 | Conv:52 Relu6:35 Add:10 Transpose:2 Dense:1 ReduceMean:1 Softmax:1 |
| litert/mobilenet_v2/fp32 | 102 | 13951272 | Conv:52 Relu6:35 Add:10 Transpose:2 Dense:1 ReduceMean:1 Softmax:1 |
| litert/mobilenet_v2/onnx_fp32 | 140 | 13979856 | Conv:52 Clip:35 Add:27 Mul:17 Pad:4 Dense:1 GlobalAveragePool:1 Softmax:1 |
| litert/mobilenet_v3_small/dynamic_range | 120 | 10147288 | Conv:54 HardSwish:19 ReduceMean:10 Mul:9 Relu6:9 ScalarMad:9 Add:6 Transpose:2 |
| litert/mobilenet_v3_small/fp16 | 120 | 10147288 | Conv:54 HardSwish:19 ReduceMean:10 Mul:9 Relu6:9 ScalarMad:9 Add:6 Transpose:2 |
| litert/mobilenet_v3_small/fp32 | 120 | 10147288 | Conv:54 HardSwish:19 ReduceMean:10 Mul:9 Relu6:9 ScalarMad:9 Add:6 Transpose:2 |
| litert/mobilenet_v3_small/onnx_fp32 | 205 | 10157104 | Conv:54 ScalarMad:47 Mul:39 Clip:28 Add:17 GlobalAveragePool:10 Pad:4 Relu:3 |

### litert: failures

| id | stage | error |
|---|---|---|
| litert/cnn/dynamic_range | CPU b1 | NullReferenceException: Object reference not set to an instance of an object. @ Unity.InferenceEngine.Layers.Conv.Execute (Unity.InferenceEngine.ExecutionContext ctx) \| Unity.InferenceEngine.Worker.Schedule () \| UAIB.BenchmarkRunner.Run (Unity.InferenceEngine.Model model, Unity.InferenceEngine.Backe |
| litert/mobilenet_v3_small/dynamic_range | CPU b1 | NullReferenceException: Object reference not set to an instance of an object. @ Unity.InferenceEngine.Layers.Conv.Execute (Unity.InferenceEngine.ExecutionContext ctx) \| Unity.InferenceEngine.Worker.Schedule () \| UAIB.BenchmarkRunner.Run (Unity.InferenceEngine.Model model, Unity.InferenceEngine.Backe |

## pytorch

### status (CPU, batch 1)

| model | bf16 | fp16 | fp32_dynamic | fp32_dynamic_nosym | fp32_static | fp32_static+sentis_fp16 | fp32_static+sentis_uint8 | onnx_fp32 | onnx_fp32_dynamic | fp32_dynamic_seq | onnx_fp32_dynamic_seq | fp32_dynamic_seq_nosym |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn | ✅ | ✅ | not in build | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | - | - | - |
| linear_relu | ✅ | ✅ | ✅ | - | ✅ | ✅ | ✅ | ✅ | ✅ | - | - | - |
| lstm | ✅ | ✅ | not in build | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ export | ❌ export | ❌ export |
| mlp | ✅ | ✅ | ✅ | - | ✅ | ✅ | ✅ | ✅ | ✅ | - | - | - |
| mobilenet_v3_small | ✅ | ✅ | not in build | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | - | - | - |
| resnet18 | ✅ | ✅ | not in build | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | - | - | - |
| transformer | ✅ | ✅ | not in build | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | not in build | ✅ | ✅ |

### details

| id | import | import_ms | load_ms | layers | sentis_MB | cpu | cpu_p50_ms | cpu_e2e_p50_ms | gpu | gpu_p50_ms | maxabs_vs_pytorch | top1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pytorch/cnn/bf16 | - | - | 0.2865 | 9 | 0.0955 | ok | 0.2966 | 0.3078 | skipped | - | 6.31e-04 | 1 |
| pytorch/cnn/fp16 | - | - | 0.4351 | 9 | 0.0955 | ok | 0.3051 | 0.3104 | skipped | - | 6.31e-05 | 1 |
| pytorch/cnn/fp32_dynamic | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/cnn/fp32_dynamic_nosym | - | - | 0.2075 | 8 | 0.0958 | ok | 0.241 | 0.2465 | skipped | - | 2.98e-08 | 1 |
| pytorch/cnn/fp32_static | - | - | 0.3739 | 9 | 0.0955 | ok | 0.303 | 0.3101 | skipped | - | 1.86e-08 | 1 |
| pytorch/cnn/fp32_static+sentis_fp16 | - | - | 0.3568 | 16 | 0.0503 | ok | 0.3197 | 0.3346 | skipped | - | 5.88e-05 | 1 |
| pytorch/cnn/fp32_static+sentis_uint8 | - | - | 0.1923 | 16 | 0.0274 | ok | 0.3043 | 0.3106 | skipped | - | 0.0013 | 1 |
| pytorch/cnn/onnx_fp32 | - | - | 0.2574 | 8 | 0.0955 | ok | 0.2911 | 0.2977 | skipped | - | 5.96e-08 | 1 |
| pytorch/cnn/onnx_fp32_dynamic | - | - | 0.2088 | 8 | 0.0961 | ok | 0.273 | 0.2786 | skipped | - | 5.96e-08 | 1 |
| pytorch/linear_relu/bf16 | - | - | 0.0448 | 3 | 0.0014 | ok | 0.0271 | 0.0263 | skipped | - | 0.001 | - |
| pytorch/linear_relu/fp16 | - | - | 0.0494 | 3 | 0.0014 | ok | 0.0247 | 0.0243 | skipped | - | 1.05e-04 | - |
| pytorch/linear_relu/fp32_dynamic | - | - | 0.0454 | 3 | 0.0015 | ok | 0.027 | 0.028 | skipped | - | 1.19e-07 | - |
| pytorch/linear_relu/fp32_static | - | - | 0.0439 | 3 | 0.0014 | ok | 0.0256 | 0.0246 | skipped | - | 1.19e-07 | - |
| pytorch/linear_relu/fp32_static+sentis_fp16 | - | - | 0.0531 | 4 | 0.0013 | ok | 0.0355 | 0.0381 | skipped | - | 1.17e-04 | - |
| pytorch/linear_relu/fp32_static+sentis_uint8 | - | - | 0.0355 | 4 | 0.0012 | ok | 0.0424 | 0.0437 | skipped | - | 0.0019 | - |
| pytorch/linear_relu/onnx_fp32 | - | - | 0.033 | 1 | 0.0011 | ok | 0.0193 | 0.0205 | skipped | - | 1.19e-07 | - |
| pytorch/linear_relu/onnx_fp32_dynamic | - | - | 0.0365 | 1 | 0.0012 | ok | 0.0166 | 0.0184 | skipped | - | 1.19e-07 | - |
| pytorch/lstm/bf16 | - | - | 7.568 | 765 | 0.7652 | ok | 5.228 | 5.508 | skipped | - | 3.89e-04 | - |
| pytorch/lstm/fp16 | - | - | 13.97 | 765 | 0.7652 | ok | 5.463 | 5.162 | skipped | - | 4.96e-05 | - |
| pytorch/lstm/fp32_dynamic | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/lstm/fp32_dynamic_seq | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/lstm/fp32_static | - | - | 8.835 | 765 | 0.7652 | ok | 5.21 | 5.159 | skipped | - | 1.30e-08 | - |
| pytorch/lstm/fp32_static+sentis_fp16 | - | - | 11.77 | 806 | 0.4618 | ok | 5.56 | 5.753 | skipped | - | 1.88e-05 | - |
| pytorch/lstm/fp32_static+sentis_uint8 | - | - | 13.16 | 806 | 0.3086 | ok | 4.986 | 5.26 | skipped | - | 3.87e-04 | - |
| pytorch/lstm/onnx_fp32 | - | - | 0.2152 | 10 | 0.0605 | ok | 0.7171 | 0.7462 | skipped | - | 1.49e-08 | - |
| pytorch/lstm/onnx_fp32_dynamic | - | - | 0.4928 | 15 | 0.0624 | ok | 0.7892 | 0.7627 | skipped | - | 1.49e-08 | - |
| pytorch/lstm/onnx_fp32_dynamic_seq | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/mlp/bf16 | - | - | 0.1217 | 8 | 0.1012 | ok | 0.0949 | 0.0988 | skipped | - | 5.62e-04 | 1 |
| pytorch/mlp/fp16 | - | - | 0.1782 | 8 | 0.1012 | ok | 0.0961 | 0.1019 | skipped | - | 8.39e-05 | 1 |
| pytorch/mlp/fp32_dynamic | - | - | 0.1435 | 8 | 0.1015 | ok | 0.1141 | 0.116 | skipped | - | 3.73e-08 | 1 |
| pytorch/mlp/fp32_static | - | - | 0.1199 | 8 | 0.1012 | ok | 0.099 | 0.1005 | skipped | - | 3.73e-08 | 1 |
| pytorch/mlp/fp32_static+sentis_fp16 | - | - | 0.1866 | 11 | 0.0523 | ok | 0.1542 | 0.1604 | skipped | - | 8.03e-05 | 1 |
| pytorch/mlp/fp32_static+sentis_uint8 | - | - | 0.1158 | 11 | 0.0278 | ok | 0.1326 | 0.1355 | skipped | - | 0.0013 | 1 |
| pytorch/mlp/onnx_fp32 | - | - | 0.1401 | 3 | 0.1007 | ok | 0.0674 | 0.0702 | skipped | - | 4.47e-08 | 1 |
| pytorch/mlp/onnx_fp32_dynamic | - | - | 0.1352 | 3 | 0.1009 | ok | 0.0799 | 0.0776 | skipped | - | 4.47e-08 | 1 |
| pytorch/mobilenet_v3_small/bf16 | - | - | 12.42 | 201 | 9.726 | ok | 10.21 | 10 | skipped | - | 0.5712 | 1 |
| pytorch/mobilenet_v3_small/fp16 | - | - | 9.732 | 201 | 9.726 | ok | 9.382 | 9.788 | skipped | - | 0.0598 | 1 |
| pytorch/mobilenet_v3_small/fp32_dynamic | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/mobilenet_v3_small/fp32_dynamic_nosym | - | - | 10.83 | 200 | 9.74 | ok | 9.101 | 8.914 | skipped | - | 1.38e-05 | 1 |
| pytorch/mobilenet_v3_small/fp32_static | - | - | 7.699 | 201 | 9.726 | ok | 9.727 | 9.987 | skipped | - | 1.14e-05 | 1 |
| pytorch/mobilenet_v3_small/fp32_static+sentis_fp16 | - | - | 8.535 | 307 | 4.906 | ok | 11.39 | 11.83 | skipped | - | 0.0331 | 1 |
| pytorch/mobilenet_v3_small/fp32_static+sentis_uint8 | - | - | 15.17 | 307 | 2.491 | ok | 11.04 | 11.16 | skipped | - | 5.075 | 0 |
| pytorch/mobilenet_v3_small/onnx_fp32 | - | - | 5.433 | 108 | 9.709 | ok | 5.51 | 5.959 | skipped | - | 7.63e-06 | 1 |
| pytorch/mobilenet_v3_small/onnx_fp32_dynamic | - | - | 8.528 | 108 | 9.717 | ok | 5.486 | 5.393 | skipped | - | 7.63e-06 | 1 |
| pytorch/probe_adaptive_pool_nonuniform/raw | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_adaptive_pool_nonuniform/workaround | - | - | 0.5851 | 35 | 0.0086 | ok | 0.1694 | 0.1814 | skipped | - | 1.19e-07 | - |
| pytorch/probe_buffer_mutation/raw | - | - | 0.0328 | 1 | 5.80e-04 | ok | 0.01 | 0.0107 | skipped | - | 0 | - |
| pytorch/probe_buffer_mutation/workaround | - | - | 0.0364 | 1 | 5.80e-04 | ok | 0.0077 | 0.0086 | skipped | - | 0 | - |
| pytorch/probe_cdist/raw | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_cdist/workaround | - | - | 0.1736 | 14 | 0.003 | ok | 0.1086 | 0.1126 | skipped | - | 9.54e-07 | - |
| pytorch/probe_embedding_bag/raw | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_embedding_bag/workaround | - | - | 0.0514 | 2 | 0.0069 | ok | 0.0443 | 0.043 | skipped | - | 5.96e-08 | - |
| pytorch/probe_fft_rfft/raw | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_fft_rfft/workaround | - | - | 0.1695 | 10 | 0.0063 | ok | 0.1215 | 0.1166 | skipped | - | 1.91e-06 | - |
| pytorch/probe_groupnorm/raw | - | - | 0.0977 | 5 | 0.0015 | ok | 0.1457 | 0.1681 | skipped | - | 9.54e-07 | - |
| pytorch/probe_groupnorm/workaround | - | - | 0.3043 | 12 | 0.0028 | ok | 0.1398 | 0.1339 | skipped | - | 9.54e-07 | - |
| pytorch/probe_layernorm_2d/raw | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_layernorm_2d/workaround | - | - | 0.1028 | 3 | 0.0021 | ok | 0.0281 | 0.0291 | skipped | - | 5.96e-07 | - |
| pytorch/probe_layernorm_no_affine/raw | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_layernorm_no_affine/workaround | - | - | 0.0234 | 1 | 0.0011 | ok | 0.0173 | 0.0223 | skipped | - | 4.77e-07 | - |
| pytorch/probe_maxpool_ceil/raw | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_maxpool_ceil/workaround | - | - | 0.0523 | 2 | 9.92e-04 | ok | 0.0607 | 0.0623 | skipped | - | 0 | - |
| pytorch/probe_sdpa/raw | - | - | 0.4582 | 18 | 0.0079 | ok | 0.212 | 0.2198 | skipped | - | 6.56e-07 | - |
| pytorch/probe_sdpa/workaround | - | - | 0.2375 | 11 | 0.0026 | ok | 0.149 | 0.1585 | skipped | - | 2.38e-07 | - |
| pytorch/resnet18/bf16 | - | - | 24.85 | 46 | 44.59 | ok | 26.88 | 26.83 | skipped | - | 0.0865 | 1 |
| pytorch/resnet18/fp16 | - | - | 24.66 | 46 | 44.59 | ok | 24.25 | 25.42 | skipped | - | 0.0118 | 1 |
| pytorch/resnet18/fp32_dynamic | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/resnet18/fp32_dynamic_nosym | - | - | 16.18 | 45 | 44.59 | ok | 21.05 | 20.76 | skipped | - | 3.81e-06 | 1 |
| pytorch/resnet18/fp32_static | - | - | 18.92 | 46 | 44.59 | ok | 22.43 | 24 | skipped | - | 4.77e-06 | 1 |
| pytorch/resnet18/fp32_static+sentis_fp16 | - | - | 17.94 | 87 | 22.31 | ok | 39.62 | 41.58 | skipped | - | 0.0075 | 1 |
| pytorch/resnet18/fp32_static+sentis_uint8 | - | - | 77.92 | 87 | 11.17 | ok | 34.92 | 36.22 | skipped | - | 0.6933 | 1 |
| pytorch/resnet18/onnx_fp32 | - | - | 31.02 | 40 | 44.59 | ok | 24.14 | 25.11 | skipped | - | 4.77e-06 | 1 |
| pytorch/resnet18/onnx_fp32_dynamic | - | - | 25.24 | 40 | 44.59 | ok | 23.3 | 22.99 | skipped | - | 4.77e-06 | 1 |
| pytorch/transformer/bf16 | - | - | 2.184 | 123 | 0.2884 | ok | 1.292 | 1.307 | skipped | - | 0.0011 | 1 |
| pytorch/transformer/fp16 | - | - | 1.541 | 123 | 0.2884 | ok | 1.336 | 1.337 | skipped | - | 8.12e-05 | 1 |
| pytorch/transformer/fp32_dynamic | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/transformer/fp32_dynamic_seq | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/transformer/fp32_static | - | - | 1.511 | 123 | 0.2884 | ok | 1.372 | 1.359 | skipped | - | 5.22e-08 | 1 |
| pytorch/transformer/fp32_static+sentis_fp16 | - | - | 1.552 | 132 | 0.1635 | ok | 1.478 | 1.482 | skipped | - | 8.62e-05 | 1 |
| pytorch/transformer/fp32_static+sentis_uint8 | - | - | 1.372 | 132 | 0.1006 | ok | 1.399 | 1.427 | skipped | - | 0.0017 | 1 |
| pytorch/transformer/onnx_fp32 | - | - | 0.7659 | 72 | 0.2678 | ok | 0.8619 | 0.8678 | skipped | - | 1.04e-07 | 1 |
| pytorch/transformer/onnx_fp32_dynamic | - | - | 1.148 | 78 | 0.2728 | ok | 0.9951 | 1.01 | skipped | - | 1.04e-07 | 1 |
| pytorch/transformer/onnx_fp32_dynamic_seq | - | - | 1.09 | 78 | 0.2735 | ok | 0.9365 | 0.9439 | skipped | - | 1.04e-07 | 1 |
| pytorch/lstm/fp32_dynamic_nosym | - | - | 12.75 | 670 | 1.211 | ok | 3.535 | 3.521 | skipped | - | 1.49e-08 | - |
| pytorch/lstm/fp32_dynamic_seq_nosym | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/transformer/fp32_dynamic_nosym | - | - | 2.748 | 111 | 0.289 | ok | 1.666 | 1.645 | skipped | - | 5.22e-08 | 1 |
| pytorch/transformer/fp32_dynamic_seq_nosym | - | - | 1.655 | 111 | 0.2873 | ok | 1.725 | 1.756 | skipped | - | 5.22e-08 | 1 |

### graph structure (Sentis layers after import)

| id | layer_count | constant_bytes | top_ops |
|---|---|---|---|
| pytorch/cnn/bf16 | 9 | 96952 | Conv:3 MaxPool:2 Add:1 MatMul:1 ReduceMean:1 Reshape:1 |
| pytorch/cnn/fp16 | 9 | 96952 | Conv:3 MaxPool:2 Add:1 MatMul:1 ReduceMean:1 Reshape:1 |
| pytorch/cnn/fp32_dynamic_nosym | 8 | 96944 | Conv:3 MaxPool:2 Add:1 MatMul:1 ReduceMean:1 |
| pytorch/cnn/fp32_static | 9 | 96952 | Conv:3 MaxPool:2 Add:1 MatMul:1 ReduceMean:1 Reshape:1 |
| pytorch/cnn/onnx_fp32 | 8 | 96952 | Conv:3 MaxPool:2 Dense:1 ReduceMean:1 Reshape:1 |
| pytorch/cnn/onnx_fp32_dynamic | 8 | 96952 | Conv:3 MaxPool:2 Dense:1 ReduceMean:1 Reshape:1 |
| pytorch/linear_relu/bf16 | 3 | 544 | Add:1 MatMul:1 Relu:1 |
| pytorch/linear_relu/fp16 | 3 | 544 | Add:1 MatMul:1 Relu:1 |
| pytorch/linear_relu/fp32_dynamic | 3 | 544 | Add:1 MatMul:1 Relu:1 |
| pytorch/linear_relu/fp32_static | 3 | 544 | Add:1 MatMul:1 Relu:1 |
| pytorch/linear_relu/onnx_fp32 | 1 | 544 | Dense:1 |
| pytorch/linear_relu/onnx_fp32_dynamic | 1 | 544 | Dense:1 |
| pytorch/lstm/bf16 | 765 | 671704 | Add:121 Mul:120 Sigmoid:120 Reshape:80 Tanh:80 ScalarMad:78 MatMul:41 Slice:40 |
| pytorch/lstm/fp16 | 765 | 671704 | Add:121 Mul:120 Sigmoid:120 Reshape:80 Tanh:80 ScalarMad:78 MatMul:41 Slice:40 |
| pytorch/lstm/fp32_static | 765 | 671704 | Add:121 Mul:120 Sigmoid:120 Reshape:80 Tanh:80 ScalarMad:78 MatMul:41 Slice:40 |
| pytorch/lstm/onnx_fp32 | 10 | 60080 | Transpose:4 LSTM:2 Reshape:2 Dense:1 Select:1 |
| pytorch/lstm/onnx_fp32_dynamic | 15 | 59972 | Transpose:4 LSTM:2 Reshape:2 Slice:2 Concat:1 Dense:1 Expand:1 Select:1 |
| pytorch/mlp/bf16 | 8 | 104488 | Add:3 MatMul:3 Relu:2 |
| pytorch/mlp/fp16 | 8 | 104488 | Add:3 MatMul:3 Relu:2 |
| pytorch/mlp/fp32_dynamic | 8 | 104488 | Add:3 MatMul:3 Relu:2 |
| pytorch/mlp/fp32_static | 8 | 104488 | Add:3 MatMul:3 Relu:2 |
| pytorch/mlp/onnx_fp32 | 3 | 104488 | Dense:3 |
| pytorch/mlp/onnx_fp32_dynamic | 3 | 104488 | Dense:3 |
| pytorch/mobilenet_v3_small/bf16 | 201 | 10147512 | Clip:56 Conv:52 ScalarMad:44 Mul:28 ReduceMean:10 Add:8 MatMul:2 Reshape:1 |
| pytorch/mobilenet_v3_small/fp16 | 201 | 10147512 | Clip:56 Conv:52 ScalarMad:44 Mul:28 ReduceMean:10 Add:8 MatMul:2 Reshape:1 |
| pytorch/mobilenet_v3_small/fp32_dynamic_nosym | 200 | 10147504 | Clip:56 Conv:52 ScalarMad:44 Mul:28 ReduceMean:10 Add:8 MatMul:2 |
| pytorch/mobilenet_v3_small/fp32_static | 201 | 10147512 | Clip:56 Conv:52 ScalarMad:44 Mul:28 ReduceMean:10 Add:8 MatMul:2 Reshape:1 |
| pytorch/mobilenet_v3_small/onnx_fp32 | 108 | 10147216 | Conv:52 HardSwish:19 ReduceMean:10 HardSigmoid:9 Mul:9 Add:6 Dense:2 Reshape:1 |
| pytorch/mobilenet_v3_small/onnx_fp32_dynamic | 108 | 10147216 | Conv:52 HardSwish:19 ReduceMean:10 HardSigmoid:9 Mul:9 Add:6 Dense:2 Reshape:1 |
| pytorch/resnet18/bf16 | 46 | 46738864 | Conv:20 Add:9 Relu:8 ScalarMad:5 MatMul:1 MaxPool:1 ReduceMean:1 Reshape:1 |
| pytorch/resnet18/fp16 | 46 | 46738864 | Conv:20 Add:9 Relu:8 ScalarMad:5 MatMul:1 MaxPool:1 ReduceMean:1 Reshape:1 |
| pytorch/resnet18/fp32_dynamic_nosym | 45 | 46738856 | Conv:20 Add:9 Relu:8 ScalarMad:5 MatMul:1 MaxPool:1 ReduceMean:1 |
| pytorch/resnet18/fp32_static | 46 | 46738864 | Conv:20 Add:9 Relu:8 ScalarMad:5 MatMul:1 MaxPool:1 ReduceMean:1 Reshape:1 |
| pytorch/resnet18/onnx_fp32 | 40 | 46738864 | Conv:20 Add:8 Relu:8 Dense:1 MaxPool:1 ReduceMean:1 Reshape:1 |
| pytorch/resnet18/onnx_fp32_dynamic | 40 | 46738864 | Conv:20 Add:8 Relu:8 Dense:1 MaxPool:1 ReduceMean:1 Reshape:1 |
| pytorch/transformer/bf16 | 123 | 279188 | Reshape:42 Transpose:16 Add:13 MatMul:13 ScalarMad:8 Select:6 LayerNormalization:4 NotEqual:4 |
| pytorch/transformer/fp16 | 123 | 279188 | Reshape:42 Transpose:16 Add:13 MatMul:13 ScalarMad:8 Select:6 LayerNormalization:4 NotEqual:4 |
| pytorch/transformer/fp32_static | 123 | 279188 | Reshape:42 Transpose:16 Add:13 MatMul:13 ScalarMad:8 Select:6 LayerNormalization:4 NotEqual:4 |
| pytorch/transformer/onnx_fp32 | 72 | 267080 | Reshape:18 Transpose:14 Dense:7 Select:6 Add:4 LayerNormalization:4 MatMul:4 ScalarMad:4 |
| pytorch/transformer/onnx_fp32_dynamic | 78 | 267136 | Reshape:22 Transpose:16 Dense:7 Select:6 Add:4 LayerNormalization:4 MatMul:4 ScalarMad:4 |
| pytorch/transformer/onnx_fp32_dynamic_seq | 78 | 267136 | Reshape:22 Transpose:16 Dense:7 Select:6 Add:4 LayerNormalization:4 MatMul:4 ScalarMad:4 |
| pytorch/lstm/fp32_dynamic_nosym | 670 | 1136008 | Mul:118 Sigmoid:118 Add:117 Tanh:80 MatMul:79 ScalarMad:76 Split:40 Select:21 |
| pytorch/transformer/fp32_dynamic_nosym | 111 | 270380 | Conv:30 Transpose:30 MatMul:17 ScalarMad:12 Softmax:8 Add:5 LayerNormalization:4 Concat:2 |
| pytorch/transformer/fp32_dynamic_seq_nosym | 111 | 270380 | Conv:30 Transpose:30 MatMul:17 ScalarMad:12 Softmax:8 Add:5 LayerNormalization:4 Concat:2 |
