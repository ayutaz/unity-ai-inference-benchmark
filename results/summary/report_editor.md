# Unity editor results

- import ok: 107/135
- CPU inference ok: 105/107
- GPUCompute inference ok: 0/0 (skipped 107)

## litert

### status (CPU, batch 1)

| model | dynamic_range | fp16 | fp32 | fp32+sentis_fp16 | fp32+sentis_uint8 | int8_float_io | int8_int8_io | onnx_fp32 |
|---|---|---|---|---|---|---|---|---|
| cnn | ⚠️ CPU failed | ✅ | ✅ | ✅ | ✅ | ❌ import | ❌ import | ✅ |
| efficientnet_lite0 | ❌ import | ✅ | ✅ | ✅ | ✅ | ❌ import | ❌ import | ✅ |
| linear_relu | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ import | ❌ import | ✅ |
| mlp | ❌ import | ✅ | ✅ | ✅ | ✅ | ❌ import | ❌ import | ✅ |
| mobilenet_v2 | ❌ import | ✅ | ✅ | ✅ | ✅ | ❌ import | ❌ import | ✅ |
| mobilenet_v3_small | ⚠️ CPU failed | ✅ | ✅ | ✅ | ✅ | ❌ import | ❌ import | ✅ |

### details

| id | import | import_ms | load_ms | layers | sentis_MB | cpu | cpu_p50_ms | cpu_e2e_p50_ms | gpu | gpu_p50_ms | maxabs_vs_keras | top1 | maxabs_vs_litert |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| litert/cnn/dynamic_range | ✅ | 78.26 | 1.122 | 9 | 0.0954 | failed | - | - | skipped | - | - | - | - |
| litert/cnn/fp16 | ✅ | 71.18 | 0.7612 | 9 | 0.0954 | ok | 0.4454 | 0.4418 | skipped | - | 1.68e-04 | 1 | 1.79e-07 |
| litert/cnn/fp32 | ✅ | 72.73 | 3.213 | 9 | 0.0954 | ok | 0.459 | 0.441 | skipped | - | 1.49e-07 | 1 | 1.19e-07 |
| litert/cnn/fp32+sentis_fp16 | ✅ | 66.52 | 0.8184 | 16 | 0.0502 | ok | 0.5137 | 0.566 | skipped | - | 1.66e-04 | 1 | 1.66e-04 |
| litert/cnn/fp32+sentis_uint8 | ✅ | 95.84 | 1.181 | 16 | 0.0273 | ok | 0.5116 | 0.5568 | skipped | - | 0.0056 | 1 | 0.0056 |
| litert/cnn/int8_float_io | ❌ | 52.26 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/cnn/int8_int8_io | ❌ | 61.63 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/cnn/onnx_fp32 | ✅ | 55.14 | 0.8283 | 9 | 0.0954 | ok | 0.4216 | 0.4321 | skipped | - | 1.19e-07 | 1 | - |
| litert/efficientnet_lite0/dynamic_range | ❌ | 176.3 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/efficientnet_lite0/fp16 | ✅ | 1039 | 27.05 | 95 | 17.69 | ok | 24.56 | 27.2 | skipped | - | 0.0136 | 1 | 9.78e-06 |
| litert/efficientnet_lite0/fp32 | ✅ | 1004 | 39.14 | 95 | 17.69 | ok | 29.19 | 29.2 | skipped | - | 9.80e-06 | 1 | 9.18e-06 |
| litert/efficientnet_lite0/fp32+sentis_fp16 | ✅ | 1161 | 49.73 | 194 | 8.871 | ok | 38.2 | 37.73 | skipped | - | 0.0136 | 1 | 0.0136 |
| litert/efficientnet_lite0/fp32+sentis_uint8 | ✅ | 1041 | 49.12 | 194 | 4.458 | ok | 34.82 | 36.9 | skipped | - | 0.2351 | 1 | 0.2351 |
| litert/efficientnet_lite0/int8_float_io | ❌ | 150.9 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/efficientnet_lite0/int8_int8_io | ❌ | 266.7 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/efficientnet_lite0/onnx_fp32 | ✅ | 875.3 | 29.88 | 127 | 17.73 | ok | 31.12 | 32.43 | skipped | - | 8.12e-06 | 1 | - |
| litert/linear_relu/dynamic_range | ✅ | 65.56 | 0.1896 | 2 | 0.0012 | ok | 0.0616 | 0.077 | skipped | - | 0 | - | 0 |
| litert/linear_relu/fp16 | ✅ | 78.16 | 0.1994 | 2 | 0.0012 | ok | 0.0746 | 0.0877 | skipped | - | 3.27e-04 | - | 0 |
| litert/linear_relu/fp32 | ✅ | 69.53 | 0.1925 | 2 | 0.0012 | ok | 0.0627 | 0.0665 | skipped | - | 0 | - | 0 |
| litert/linear_relu/fp32+sentis_fp16 | ✅ | 70.44 | 0.1126 | 3 | 0.0011 | ok | 0.0942 | 0.0985 | skipped | - | 3.27e-04 | - | 3.27e-04 |
| litert/linear_relu/fp32+sentis_uint8 | ✅ | 64.15 | 0.0977 | 3 | 9.96e-04 | ok | 0.0874 | 0.0976 | skipped | - | 0.0088 | - | 0.0088 |
| litert/linear_relu/int8_float_io | ❌ | 72.64 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/linear_relu/int8_int8_io | ❌ | 57.3 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/linear_relu/onnx_fp32 | ✅ | 53.06 | 0.1058 | 2 | 0.0012 | ok | 0.0419 | 0.0528 | skipped | - | 0 | - | - |
| litert/mlp/dynamic_range | ❌ | 65 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mlp/fp16 | ✅ | 67.94 | 0.4169 | 5 | 0.0997 | ok | 0.1584 | 0.1613 | skipped | - | 4.48e-04 | 1 | 0 |
| litert/mlp/fp32 | ✅ | 68.68 | 0.2931 | 5 | 0.0997 | ok | 0.1668 | 0.1921 | skipped | - | 0 | 1 | 0 |
| litert/mlp/fp32+sentis_fp16 | ✅ | 67 | 0.2554 | 8 | 0.0508 | ok | 0.2625 | 0.2734 | skipped | - | 4.48e-04 | 1 | 4.48e-04 |
| litert/mlp/fp32+sentis_uint8 | ✅ | 85.25 | 0.8568 | 8 | 0.0263 | ok | 0.2782 | 0.2518 | skipped | - | 0.0067 | 1 | 0.0067 |
| litert/mlp/int8_float_io | ❌ | 68.42 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mlp/int8_int8_io | ❌ | 76.55 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mlp/onnx_fp32 | ✅ | 69.5 | 0.2945 | 5 | 0.0998 | ok | 0.159 | 0.1707 | skipped | - | 0 | 1 | - |
| litert/mobilenet_v2/dynamic_range | ❌ | 255.8 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mobilenet_v2/fp16 | ✅ | 990.7 | 32.55 | 102 | 13.33 | ok | 25.99 | 27.19 | skipped | - | 9.03e-04 | 1 | 1.55e-06 |
| litert/mobilenet_v2/fp32 | ✅ | 617.1 | 30.52 | 102 | 13.33 | ok | 24.39 | 25.88 | skipped | - | 5.74e-07 | 1 | 6.03e-07 |
| litert/mobilenet_v2/fp32+sentis_fp16 | ✅ | 799.8 | 44.71 | 208 | 6.695 | ok | 33.81 | 34.03 | skipped | - | 0.0011 | 1 | 0.0011 |
| litert/mobilenet_v2/fp32+sentis_uint8 | ✅ | 1037 | 41.52 | 208 | 3.372 | ok | 34.49 | 35.29 | skipped | - | 0.1741 | 1 | 0.1741 |
| litert/mobilenet_v2/int8_float_io | ❌ | 192.6 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mobilenet_v2/int8_int8_io | ❌ | 329.2 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mobilenet_v2/onnx_fp32 | ✅ | 1036 | 53.03 | 140 | 13.37 | ok | 28.28 | 29.8 | skipped | - | 1.16e-06 | 1 | - |
| litert/mobilenet_v3_small/dynamic_range | ✅ | 665.5 | 32.01 | 120 | 9.711 | failed | - | - | skipped | - | - | - | - |
| litert/mobilenet_v3_small/fp16 | ✅ | 787.3 | 34.12 | 120 | 9.711 | ok | 7.867 | 9.02 | skipped | - | 0.0025 | 0 | 2.76e-07 |
| litert/mobilenet_v3_small/fp32 | ✅ | 816.3 | 42.97 | 120 | 9.711 | ok | 8.702 | 9.441 | skipped | - | 5.07e-07 | 1 | 3.35e-07 |
| litert/mobilenet_v3_small/fp32+sentis_fp16 | ✅ | 495.2 | 19.77 | 228 | 4.886 | ok | 13.91 | 13.64 | skipped | - | 0.0019 | 0 | 0.0019 |
| litert/mobilenet_v3_small/fp32+sentis_uint8 | ✅ | 720.8 | 32.09 | 228 | 2.47 | ok | 12.23 | 12.67 | skipped | - | 0.1306 | 0 | 0.1306 |
| litert/mobilenet_v3_small/int8_float_io | ❌ | 144.5 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mobilenet_v3_small/int8_int8_io | ❌ | 206.5 | - | 0 | - | - | - | - | - | - | - | - | - |
| litert/mobilenet_v3_small/onnx_fp32 | ✅ | 564.6 | 32.87 | 205 | 9.736 | ok | 15.52 | 17.47 | skipped | - | 6.18e-07 | 1 | - |
| litert/signature_model/classify | ✅ | 81.79 | 0.2761 | 3 | 0.0016 | ok | 0.123 | 0.1583 | skipped | - | - | - | 2.98e-08 |
| litert/signature_model/default | ✅ | 81.74 | 0.2894 | 3 | 0.0016 | ok | 0.1224 | 0.1377 | skipped | - | - | - | 2.98e-08 |
| litert/signature_model/embed | ✅ | 75.99 | 0.1271 | 0 | 9.19e-04 | ok | 0.0057 | 0.0079 | skipped | - | - | - | - |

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
| litert/cnn/int8_float_io | import | LiteRTImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): QUANTIZE \| Asset import failed, "Assets/Models/litert/cnn/int8_float_io.tflite" > LiteRTImportException: Model contains unsupported operators or data types. Se |
| litert/cnn/int8_int8_io | import | LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float \| Asset import failed, "Assets/Models/litert/cnn/int8_int8_io.tflite" > LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float |
| litert/efficientnet_lite0/dynamic_range | import | LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float \| Asset import failed, "Assets/Models/litert/efficientnet_lite0/dynamic_range.tflite" > LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expec |
| litert/efficientnet_lite0/int8_float_io | import | LiteRTImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): QUANTIZE \| Asset import failed, "Assets/Models/litert/efficientnet_lite0/int8_float_io.tflite" > LiteRTImportException: Model contains unsupported operators or |
| litert/efficientnet_lite0/int8_int8_io | import | LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float \| Asset import failed, "Assets/Models/litert/efficientnet_lite0/int8_int8_io.tflite" > LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expect |
| litert/linear_relu/int8_float_io | import | LiteRTImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): QUANTIZE \| Asset import failed, "Assets/Models/litert/linear_relu/int8_float_io.tflite" > LiteRTImportException: Model contains unsupported operators or data t |
| litert/linear_relu/int8_int8_io | import | LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float \| Asset import failed, "Assets/Models/litert/linear_relu/int8_int8_io.tflite" > LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type |
| litert/mlp/dynamic_range | import | LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float \| Asset import failed, "Assets/Models/litert/mlp/dynamic_range.tflite" > LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float |
| litert/mlp/int8_float_io | import | LiteRTImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): QUANTIZE \| Asset import failed, "Assets/Models/litert/mlp/int8_float_io.tflite" > LiteRTImportException: Model contains unsupported operators or data types. Se |
| litert/mlp/int8_int8_io | import | LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float \| Asset import failed, "Assets/Models/litert/mlp/int8_int8_io.tflite" > LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float |
| litert/mobilenet_v2/dynamic_range | import | LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float \| Asset import failed, "Assets/Models/litert/mobilenet_v2/dynamic_range.tflite" > LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected ty |
| litert/mobilenet_v2/int8_float_io | import | LiteRTImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): QUANTIZE \| Asset import failed, "Assets/Models/litert/mobilenet_v2/int8_float_io.tflite" > LiteRTImportException: Model contains unsupported operators or data  |
| litert/mobilenet_v2/int8_int8_io | import | LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float \| Asset import failed, "Assets/Models/litert/mobilenet_v2/int8_int8_io.tflite" > LiteRTLayerImportException: FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected typ |
| litert/mobilenet_v3_small/int8_float_io | import | LiteRTImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): QUANTIZE \| Asset import failed, "Assets/Models/litert/mobilenet_v3_small/int8_float_io.tflite" > LiteRTImportException: Model contains unsupported operators or |
| litert/mobilenet_v3_small/int8_int8_io | import | NullReferenceException: Object reference not set to an instance of an object \| Asset import failed, "Assets/Models/litert/mobilenet_v3_small/int8_int8_io.tflite" > NullReferenceException: Object reference not set to an instance of an object |
| litert/cnn/dynamic_range | CPU b1 | NullReferenceException: Object reference not set to an instance of an object @ Unity.InferenceEngine.Layers.Conv.Execute (Unity.InferenceEngine.ExecutionContext ctx) \| Unity.InferenceEngine.Worker.Schedule () \| UAIB.BenchmarkRunner.Run (Unity.InferenceEngine.Model model, Unity.InferenceEngine.Backen |
| litert/mobilenet_v3_small/dynamic_range | CPU b1 | NullReferenceException: Object reference not set to an instance of an object @ Unity.InferenceEngine.Layers.Conv.Execute (Unity.InferenceEngine.ExecutionContext ctx) \| Unity.InferenceEngine.Worker.Schedule () \| UAIB.BenchmarkRunner.Run (Unity.InferenceEngine.Model model, Unity.InferenceEngine.Backen |

## pytorch

### status (CPU, batch 1)

| model | bf16 | fp16 | fp32_dynamic | fp32_dynamic_nosym | fp32_static | fp32_static+sentis_fp16 | fp32_static+sentis_uint8 | onnx_fp32 | onnx_fp32_dynamic | fp32_dynamic_seq | onnx_fp32_dynamic_seq | fp32_dynamic_seq_nosym |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn | ✅ | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | - | - | - |
| linear_relu | ✅ | ✅ | ✅ | - | ✅ | ✅ | ✅ | ✅ | ✅ | - | - | - |
| lstm | ✅ | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ export | ❌ export | ❌ export |
| mlp | ✅ | ✅ | ✅ | - | ✅ | ✅ | ✅ | ✅ | ✅ | - | - | - |
| mobilenet_v3_small | ✅ | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | - | - | - |
| resnet18 | ✅ | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | - | - | - |
| transformer | ✅ | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ import | ✅ | ✅ |

### details

| id | import | import_ms | load_ms | layers | sentis_MB | cpu | cpu_p50_ms | cpu_e2e_p50_ms | gpu | gpu_p50_ms | maxabs_vs_pytorch | top1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pytorch/cnn/bf16 | ✅ | 159.5 | 0.9288 | 9 | 0.0955 | ok | 0.4639 | 0.5468 | skipped | - | 6.31e-04 | 1 |
| pytorch/cnn/fp16 | ✅ | 154 | 0.9554 | 9 | 0.0955 | ok | 0.4917 | 0.5473 | skipped | - | 6.31e-05 | 1 |
| pytorch/cnn/fp32_dynamic | ❌ | 157.9 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/cnn/fp32_dynamic_nosym | ✅ | 155.5 | 1.079 | 8 | 0.0958 | ok | 0.4248 | 0.4597 | skipped | - | 2.98e-08 | 1 |
| pytorch/cnn/fp32_static | ✅ | 150.5 | 1.255 | 9 | 0.0955 | ok | 0.4748 | 0.5778 | skipped | - | 1.86e-08 | 1 |
| pytorch/cnn/fp32_static+sentis_fp16 | ✅ | 191.9 | 0.9518 | 16 | 0.0503 | ok | 0.6491 | 0.6633 | skipped | - | 5.88e-05 | 1 |
| pytorch/cnn/fp32_static+sentis_uint8 | ✅ | 220.8 | 1.335 | 16 | 0.0274 | ok | 0.582 | 0.612 | skipped | - | 0.0013 | 1 |
| pytorch/cnn/onnx_fp32 | ✅ | 116.8 | 0.815 | 8 | 0.0955 | ok | 0.438 | 0.4731 | skipped | - | 5.96e-08 | 1 |
| pytorch/cnn/onnx_fp32_dynamic | ✅ | 121.1 | 1.998 | 8 | 0.0961 | ok | 0.4324 | 0.4524 | skipped | - | 5.96e-08 | 1 |
| pytorch/linear_relu/bf16 | ✅ | 106.5 | 0.2022 | 3 | 0.0014 | ok | 0.0977 | 0.0969 | skipped | - | 0.001 | - |
| pytorch/linear_relu/fp16 | ✅ | 113.4 | 0.2625 | 3 | 0.0014 | ok | 0.1045 | 0.1109 | skipped | - | 1.05e-04 | - |
| pytorch/linear_relu/fp32_dynamic | ✅ | 119.6 | 0.4461 | 3 | 0.0015 | ok | 0.0929 | 0.1121 | skipped | - | 1.19e-07 | - |
| pytorch/linear_relu/fp32_static | ✅ | 101.6 | 0.2473 | 3 | 0.0014 | ok | 0.0872 | 0.104 | skipped | - | 1.19e-07 | - |
| pytorch/linear_relu/fp32_static+sentis_fp16 | ✅ | 102.2 | 0.2661 | 4 | 0.0013 | ok | 0.1256 | 0.1374 | skipped | - | 1.17e-04 | - |
| pytorch/linear_relu/fp32_static+sentis_uint8 | ✅ | 115.5 | 0.302 | 4 | 0.0012 | ok | 0.1413 | 0.1436 | skipped | - | 0.0019 | - |
| pytorch/linear_relu/onnx_fp32 | ✅ | 96.8 | 0.1548 | 1 | 0.0011 | ok | 0.0577 | 0.064 | skipped | - | 1.19e-07 | - |
| pytorch/linear_relu/onnx_fp32_dynamic | ✅ | 69.07 | 0.1713 | 1 | 0.0012 | ok | 0.0422 | 0.0545 | skipped | - | 1.19e-07 | - |
| pytorch/lstm/bf16 | ✅ | 1174 | 53.81 | 765 | 0.7652 | ok | 19.45 | 19.96 | skipped | - | 3.89e-04 | - |
| pytorch/lstm/fp16 | ✅ | 1198 | 51.1 | 765 | 0.7652 | ok | 18.79 | 17.72 | skipped | - | 4.96e-05 | - |
| pytorch/lstm/fp32_dynamic | ❌ | 499.8 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/lstm/fp32_dynamic_seq | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/lstm/fp32_static | ✅ | 822.3 | 29.34 | 765 | 0.7652 | ok | 14.42 | 14.42 | skipped | - | 1.30e-08 | - |
| pytorch/lstm/fp32_static+sentis_fp16 | ✅ | 850.8 | 43.48 | 806 | 0.4618 | ok | 15.91 | 15.67 | skipped | - | 1.88e-05 | - |
| pytorch/lstm/fp32_static+sentis_uint8 | ✅ | 822.2 | 37.99 | 806 | 0.3086 | ok | 21.25 | 22.69 | skipped | - | 3.87e-04 | - |
| pytorch/lstm/onnx_fp32 | ✅ | 104.1 | 1.732 | 10 | 0.0605 | ok | 2.003 | 2.063 | skipped | - | 1.49e-08 | - |
| pytorch/lstm/onnx_fp32_dynamic | ✅ | 129.8 | 1.556 | 15 | 0.0624 | ok | 2.011 | 2.177 | skipped | - | 1.49e-08 | - |
| pytorch/lstm/onnx_fp32_dynamic_seq | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/mlp/bf16 | ✅ | 104.6 | 0.6665 | 8 | 0.1012 | ok | 0.2011 | 0.2227 | skipped | - | 5.62e-04 | 1 |
| pytorch/mlp/fp16 | ✅ | 103.9 | 0.4487 | 8 | 0.1012 | ok | 0.2113 | 0.2238 | skipped | - | 8.39e-05 | 1 |
| pytorch/mlp/fp32_dynamic | ✅ | 110.1 | 0.4948 | 8 | 0.1015 | ok | 0.2157 | 0.2307 | skipped | - | 3.73e-08 | 1 |
| pytorch/mlp/fp32_static | ✅ | 101.8 | 1.229 | 8 | 0.1012 | ok | 0.2217 | 0.2388 | skipped | - | 3.73e-08 | 1 |
| pytorch/mlp/fp32_static+sentis_fp16 | ✅ | 118.8 | 0.5719 | 11 | 0.0523 | ok | 0.3468 | 0.3448 | skipped | - | 8.03e-05 | 1 |
| pytorch/mlp/fp32_static+sentis_uint8 | ✅ | 125.1 | 0.8476 | 11 | 0.0278 | ok | 0.2929 | 0.3026 | skipped | - | 0.0013 | 1 |
| pytorch/mlp/onnx_fp32 | ✅ | 85.59 | 0.3574 | 3 | 0.1007 | ok | 0.1718 | 0.1685 | skipped | - | 4.47e-08 | 1 |
| pytorch/mlp/onnx_fp32_dynamic | ✅ | 73.89 | 0.2945 | 3 | 0.1009 | ok | 0.1555 | 0.1706 | skipped | - | 4.47e-08 | 1 |
| pytorch/mobilenet_v3_small/bf16 | ✅ | 3582 | 37.96 | 201 | 9.726 | ok | 14.45 | 16.48 | skipped | - | 0.5712 | 1 |
| pytorch/mobilenet_v3_small/fp16 | ✅ | 3351 | 35.97 | 201 | 9.726 | ok | 13.76 | 14.39 | skipped | - | 0.0598 | 1 |
| pytorch/mobilenet_v3_small/fp32_dynamic | ❌ | 2335 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/mobilenet_v3_small/fp32_dynamic_nosym | ✅ | 2799 | 32.03 | 200 | 9.74 | ok | 14.58 | 15.78 | skipped | - | 1.38e-05 | 1 |
| pytorch/mobilenet_v3_small/fp32_static | ✅ | 2779 | 40.39 | 201 | 9.726 | ok | 14.04 | 15.36 | skipped | - | 1.14e-05 | 1 |
| pytorch/mobilenet_v3_small/fp32_static+sentis_fp16 | ✅ | 3006 | 38.97 | 307 | 4.906 | ok | 20.47 | 21.34 | skipped | - | 0.0331 | 1 |
| pytorch/mobilenet_v3_small/fp32_static+sentis_uint8 | ✅ | 3085 | 48.35 | 307 | 2.491 | ok | 20.16 | 20.37 | skipped | - | 5.075 | 0 |
| pytorch/mobilenet_v3_small/onnx_fp32 | ✅ | 682.4 | 38.5 | 108 | 9.709 | ok | 10.44 | 11.86 | skipped | - | 7.63e-06 | 1 |
| pytorch/mobilenet_v3_small/onnx_fp32_dynamic | ✅ | 740.4 | 31.76 | 108 | 9.717 | ok | 10.56 | 11.32 | skipped | - | 7.63e-06 | 1 |
| pytorch/probe_adaptive_pool_nonuniform/raw | ❌ | 87.41 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_adaptive_pool_nonuniform/workaround | ✅ | 171.2 | 1.637 | 35 | 0.0086 | ok | 0.9136 | 0.8445 | skipped | - | 1.19e-07 | - |
| pytorch/probe_buffer_mutation/raw | ✅ | 74.16 | 0.0644 | 1 | 5.80e-04 | ok | 0.0214 | 0.0298 | skipped | - | 0 | - |
| pytorch/probe_buffer_mutation/workaround | ✅ | 86.59 | 0.0961 | 1 | 5.80e-04 | ok | 0.0248 | 0.0325 | skipped | - | 0 | - |
| pytorch/probe_cdist/raw | ❌ | 68.16 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_cdist/workaround | ✅ | 88.24 | 0.9931 | 14 | 0.003 | ok | 0.3363 | 0.3324 | skipped | - | 9.54e-07 | - |
| pytorch/probe_embedding_bag/raw | ❌ | 55.88 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_embedding_bag/workaround | ✅ | 57.21 | 0.1494 | 2 | 0.0069 | ok | 0.0683 | 0.0821 | skipped | - | 5.96e-08 | - |
| pytorch/probe_fft_rfft/raw | ❌ | 60.93 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_fft_rfft/workaround | ✅ | 55.31 | 0.3812 | 10 | 0.0063 | ok | 0.2467 | 0.2558 | skipped | - | 1.91e-06 | - |
| pytorch/probe_groupnorm/raw | ✅ | 109.8 | 0.5339 | 5 | 0.0015 | ok | 0.1661 | 0.174 | skipped | - | 9.54e-07 | - |
| pytorch/probe_groupnorm/workaround | ✅ | 152.5 | 0.5724 | 12 | 0.0028 | ok | 0.3485 | 0.3704 | skipped | - | 9.54e-07 | - |
| pytorch/probe_layernorm_2d/raw | ❌ | 131.2 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_layernorm_2d/workaround | ✅ | 127.5 | 0.3758 | 3 | 0.0021 | ok | 0.1322 | 0.1224 | skipped | - | 5.96e-07 | - |
| pytorch/probe_layernorm_no_affine/raw | ❌ | 81.61 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_layernorm_no_affine/workaround | ✅ | 71.18 | 0.0823 | 1 | 0.0011 | ok | 0.0443 | 0.0572 | skipped | - | 4.77e-07 | - |
| pytorch/probe_maxpool_ceil/raw | ❌ | 89.85 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/probe_maxpool_ceil/workaround | ✅ | 91.59 | 0.1246 | 2 | 9.92e-04 | ok | 0.0969 | 0.0975 | skipped | - | 0 | - |
| pytorch/probe_sdpa/raw | ✅ | 104.1 | 1.024 | 18 | 0.0079 | ok | 0.4394 | 0.524 | skipped | - | 6.56e-07 | - |
| pytorch/probe_sdpa/workaround | ✅ | 80.64 | 0.6683 | 11 | 0.0026 | ok | 0.3044 | 0.3095 | skipped | - | 2.38e-07 | - |
| pytorch/resnet18/bf16 | ✅ | 7496 | 27.12 | 46 | 44.59 | ok | 26.78 | 26.74 | skipped | - | 0.0865 | 1 |
| pytorch/resnet18/fp16 | ✅ | 8154 | 25.75 | 46 | 44.59 | ok | 26.71 | 27.64 | skipped | - | 0.0118 | 1 |
| pytorch/resnet18/fp32_dynamic | ❌ | 6501 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/resnet18/fp32_dynamic_nosym | ✅ | 6588 | 28.34 | 45 | 44.59 | ok | 27.59 | 28.65 | skipped | - | 3.81e-06 | 1 |
| pytorch/resnet18/fp32_static | ✅ | 7369 | 47.69 | 46 | 44.59 | ok | 25.38 | 26.66 | skipped | - | 4.77e-06 | 1 |
| pytorch/resnet18/fp32_static+sentis_fp16 | ✅ | 7270 | 84.59 | 87 | 22.31 | ok | 45.88 | 46 | skipped | - | 0.0075 | 1 |
| pytorch/resnet18/fp32_static+sentis_uint8 | ✅ | 7493 | 27.64 | 87 | 11.17 | ok | 41.77 | 41.23 | skipped | - | 0.6933 | 1 |
| pytorch/resnet18/onnx_fp32 | ✅ | 1248 | 36.26 | 40 | 44.59 | ok | 27.85 | 28.73 | skipped | - | 4.77e-06 | 1 |
| pytorch/resnet18/onnx_fp32_dynamic | ✅ | 1077 | 38.23 | 40 | 44.59 | ok | 27.95 | 27.6 | skipped | - | 4.77e-06 | 1 |
| pytorch/transformer/bf16 | ✅ | 261.7 | 6.029 | 123 | 0.2884 | ok | 3.275 | 3.112 | skipped | - | 0.0011 | 1 |
| pytorch/transformer/fp16 | ✅ | 214.4 | 4.051 | 123 | 0.2884 | ok | 3.004 | 3.06 | skipped | - | 8.12e-05 | 1 |
| pytorch/transformer/fp32_dynamic | ❌ | 194 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/transformer/fp32_dynamic_seq | ❌ | 179.5 | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/transformer/fp32_static | ✅ | 211.2 | 4.495 | 123 | 0.2884 | ok | 3.119 | 3.321 | skipped | - | 5.22e-08 | 1 |
| pytorch/transformer/fp32_static+sentis_fp16 | ✅ | 227.6 | 5.869 | 132 | 0.1635 | ok | 3.608 | 3.716 | skipped | - | 8.62e-05 | 1 |
| pytorch/transformer/fp32_static+sentis_uint8 | ✅ | 297.5 | 5.222 | 132 | 0.1006 | ok | 3.789 | 3.774 | skipped | - | 0.0017 | 1 |
| pytorch/transformer/onnx_fp32 | ✅ | 152.4 | 5.5 | 72 | 0.2678 | ok | 2.16 | 1.626 | skipped | - | 1.04e-07 | 1 |
| pytorch/transformer/onnx_fp32_dynamic | ✅ | 156.5 | 3.185 | 78 | 0.2728 | ok | 2.062 | 2.062 | skipped | - | 1.04e-07 | 1 |
| pytorch/transformer/onnx_fp32_dynamic_seq | ✅ | 154.6 | 4.967 | 78 | 0.2735 | ok | 2.21 | 2.155 | skipped | - | 1.04e-07 | 1 |
| pytorch/lstm/fp32_dynamic_nosym | ✅ | 628.9 | 24.43 | 670 | 1.211 | ok | 11.28 | 11.17 | skipped | - | 1.49e-08 | - |
| pytorch/lstm/fp32_dynamic_seq_nosym | - | - | - | 0 | - | - | - | - | - | - | - | - |
| pytorch/transformer/fp32_dynamic_nosym | ✅ | 274.4 | 7.639 | 111 | 0.289 | ok | 3.003 | 3.202 | skipped | - | 5.22e-08 | 1 |
| pytorch/transformer/fp32_dynamic_seq_nosym | ✅ | 299.8 | 4.503 | 111 | 0.2873 | ok | 3.102 | 3.029 | skipped | - | 5.22e-08 | 1 |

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

### pytorch: failures

| id | stage | error |
|---|---|---|
| pytorch/cnn/fp32_dynamic | import | TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported \| Asset import failed, "Assets/Models/pytorch/cnn/fp32_dynamic.pt2" > TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported |
| pytorch/lstm/fp32_dynamic | import | TorchImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): _operator.mul \| Asset import failed, "Assets/Models/pytorch/lstm/fp32_dynamic.pt2" > TorchImportException: Model contains unsupported operators or data types. S |
| pytorch/mobilenet_v3_small/fp32_dynamic | import | TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported \| Asset import failed, "Assets/Models/pytorch/mobilenet_v3_small/fp32_dynamic.pt2" > TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported |
| pytorch/probe_adaptive_pool_nonuniform/raw | import | TorchLayerImportException: torch.ops.aten._adaptive_avg_pool2d.default: Expecting inputSize 7 to be divisible by outputSize 3. Windows of different sizes are not supported \| Asset import failed, "Assets/Models/pytorch/probe_adaptive_pool_nonuniform/raw.pt2" > TorchLayerImportException: torch.ops.ate |
| pytorch/probe_cdist/raw | import | TorchImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): torch.ops.aten._cdist_forward.default \| Asset import failed, "Assets/Models/pytorch/probe_cdist/raw.pt2" > TorchImportException: Model contains unsupported oper |
| pytorch/probe_embedding_bag/raw | import | TorchImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): torch.ops.aten._embedding_bag.default \| Asset import failed, "Assets/Models/pytorch/probe_embedding_bag/raw.pt2" > TorchImportException: Model contains unsuppor |
| pytorch/probe_fft_rfft/raw | import | TorchImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): torch.ops.aten._fft_r2c.default \| Model contains unsupported data type(s): COMPLEXFLOAT \| Asset import failed, "Assets/Models/pytorch/probe_fft_rfft/raw.pt2" >  |
| pytorch/probe_layernorm_2d/raw | import | TorchLayerImportException: torch.ops.aten.native_layer_norm.default: "normalized_shape" is of rank 2. Rank greater than 1 is not supported \| Asset import failed, "Assets/Models/pytorch/probe_layernorm_2d/raw.pt2" > TorchLayerImportException: torch.ops.aten.native_layer_norm.default: "normalized_shap |
| pytorch/probe_layernorm_no_affine/raw | import | TorchLayerImportException: torch.ops.aten.native_layer_norm.default: "weight" must be provided \| Asset import failed, "Assets/Models/pytorch/probe_layernorm_no_affine/raw.pt2" > TorchLayerImportException: torch.ops.aten.native_layer_norm.default: "weight" must be provided |
| pytorch/probe_maxpool_ceil/raw | import | AssertionException: Pool.InputError: strides must have same number of values as spatial dimensions or be null \| Asset import failed, "Assets/Models/pytorch/probe_maxpool_ceil/raw.pt2" > AssertionException: Pool.InputError: strides must have same number of values as spatial dimensions or be null |
| pytorch/resnet18/fp32_dynamic | import | TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported \| Asset import failed, "Assets/Models/pytorch/resnet18/fp32_dynamic.pt2" > TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported |
| pytorch/transformer/fp32_dynamic | import | TorchImportException: Model contains unsupported operators or data types. See errors for details. \| Model contains unsupported operator(s): _operator.mul \| Asset import failed, "Assets/Models/pytorch/transformer/fp32_dynamic.pt2" > TorchImportException: Model contains unsupported operators or data t |
| pytorch/transformer/fp32_dynamic_seq | import | TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported \| Asset import failed, "Assets/Models/pytorch/transformer/fp32_dynamic_seq.pt2" > TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported |
