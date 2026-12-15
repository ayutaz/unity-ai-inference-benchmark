# Unity Sentis 2.6でLiteRT（TensorFlow Lite）モデルを直接動かす

## 初めに

Unity の推論エンジン Sentis（`com.unity.ai.inference`）は、2.4 から LiteRT（旧 TensorFlow Lite）の `.tflite` を
直接インポートできるようになりました。TensorFlow / Keras のモデルを ONNX に変換せずに Unity で使えます。

今回は Unity 6.7 + Sentis 2.6.1 で、FP32 / FP16 / 量子化した `.tflite` を入れて、同じ Keras モデルの ONNX と比べました。

- https://github.com/ayutaz/unity-ai-inference-benchmark

結果の要点です。

- FP32 / FP16 の `.tflite` は問題なく動きます。LiteRT との誤差は 1e-5 以下で、実画像 100 枚でも全画像で Keras と同じクラスを返しました。
- tf2onnx で作った ONNX より速いです。MobileNetV3 は 6.4 ms 対 11.3 ms でした。
- 量子化した `.tflite`（Dynamic Range / Full INT8）は、ほぼすべて動きません。
- 複数シグネチャの `.tflite` で 2 つ目以降のシグネチャを選ぶと、間違った出力が返ります。

GPU は検証時に VRAM が空いておらず使えなかったため、CPU の結果だけです。

## 開発環境

- Windows 11 / Ryzen 9 5900X
- Unity 6000.7.0f1（Unity 6.7）、Sentis 2.6.1
- TensorFlow 2.22.0 / Keras 3.16.0、ai-edge-litert 2.4.1、tf2onnx 1.17.0

## `.tflite` の書き出しと Unity での読み込み

Keras 3 では、`model.export()` で SavedModel を作ってから `TFLiteConverter.from_saved_model` で変換するのが確実でした。

```python
import tensorflow as tf

model.export("saved_model", format="tf_saved_model",
             input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32, name="input")])

c = tf.lite.TFLiteConverter.from_saved_model("saved_model")
c.optimizations = [tf.lite.Optimize.DEFAULT]       # FP32 ならこの 2 行は不要
c.target_spec.supported_types = [tf.float16]       # FP16
tflite = c.convert()
```

`.tflite` も `ModelAsset` としてインポートされ、推論のコードは ONNX のときと同じです。
入力は `.tflite` と同じ NHWC の形状（例: `(1, 224, 224, 3)`）のまま渡します。

```csharp
var model = ModelLoader.Load(modelAsset);
using var input = new Tensor<float>(model.inputs[0].shape.ToTensorShape());
using var worker = new Worker(model, BackendType.CPU);
worker.Schedule(input);
var output = (worker.PeekOutput() as Tensor<float>).DownloadToArray();
```

モデルは Linear+ReLU、MLP、CNN、MobileNetV2 / MobileNetV3-Small（Keras 学習済み）、EfficientNet-Lite0 の 6 つです。
速度は Windows の Standalone Player（IL2CPP）で、CPU・batch 1 の推論時間の中央値を測りました。

## 結果: インポートできるか

| model | FP32 | FP16 | Dynamic Range | Full INT8 |
|---|---|---|---|---|
| linear_relu | ✅ | ✅ | ✅（※） | ❌ |
| mlp | ✅ | ✅ | ❌ | ❌ |
| cnn | ✅ | ✅ | ❌（推論で失敗） | ❌ |
| mobilenet_v2 | ✅ | ✅ | ❌ | ❌ |
| mobilenet_v3_small | ✅ | ✅ | ❌（推論で失敗） | ❌ |
| efficientnet_lite0 | ✅ | ✅ | ❌ | ❌ |

※ 重みが小さく量子化されなかったため、実質 FP32 のまま動いています。

FP32 / FP16 はすべて動きましたが、量子化した `.tflite` は実質すべて失敗しました。エラーは次のようなものです。

```
Model contains unsupported operator(s): QUANTIZE
FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float
```

Sentis のソースを見ると、インポーターは INT8 の重みをスケールなしの Int 型として読み、量子化のパラメータ（scale / zero_point）を使っていませんでした。
そのため、`QUANTIZE` は未実装、`FULLY_CONNECTED` は型チェックで失敗、`CONV_2D` はインポートは通っても推論時に例外、となります。

また、FP16 の `.tflite` は重みがインポート時に float32 に戻されます。小さくなるのはファイルだけで、Unity 内のサイズも速度も FP32 と同じです。

## 結果: 精度と速度

| model | 誤差 vs LiteRT | 推論時間 `.tflite` / `.onnx` | レイヤー数 `.tflite` / `.onnx` |
|---|---|---|---|
| linear_relu | 0 | 0.021 / 0.016 ms | 2 / 2 |
| mlp | 0 | 0.064 / 0.060 ms | 5 / 5 |
| cnn | 1.2e-7 | 0.29 / 0.29 ms | 9 / 9 |
| mobilenet_v2 | 6.0e-7 | 18.1 / 26.3 ms | 102 / 140 |
| mobilenet_v3_small | 3.4e-7 | 6.4 / 11.3 ms | 120 / 205 |
| efficientnet_lite0 | 9.2e-6 | 17.5 / 18.3 ms | 95 / 127 |

誤差は、同じ FP32 の `.tflite` を LiteRT で実行した出力との最大絶対誤差です。
実画像 100 枚（Imagenette）でも、MobileNetV2 / V3 の FP32 / FP16 の `.tflite` は全画像で Keras と同じクラスを返しました。

速度は、大きなモデルで `.tflite` の方が速く、MobileNetV3 は ONNX の約 1.8 倍の速さでした。
`.tflite` では `HardSwish` や `Relu6` がそのまま 1 レイヤーになりますが、tf2onnx 経由では複数の演算に分解されてレイヤー数が増えます。
変換器が演算をまとめて書き出すかどうかが、そのまま速度の差になっています。

## 注意: 複数シグネチャ

2 つのシグネチャ（`classify` と `embed`）を持つ `.tflite` を作り、インポート設定で切り替えてみました。

| 選んだシグネチャ | 出力 | 結果 |
|---|---|---|
| `classify`（1 つ目） | `probs` (1, 4) | ✅ LiteRT と一致 |
| `embed`（2 つ目） | `features` (8, 16) | ❌ 形状から違う（本来は (1, 8)） |

インポート時には `Multiple subgraphs are not supported. Using the first subgraph.` という警告が出るだけです。

TFLiteConverter はシグネチャごとに別のサブグラフを作りますが、Sentis は 1 つ目のサブグラフしか変換しません。
それなのに出力の対応付けには選んだシグネチャの番号を使うため、`embed` では 1 つ目のサブグラフの重みがそのまま出力として返ってきます。
シグネチャごとに別の `.tflite` に変換しておくのが安全です。

## 参考

* [Export and convert a file to LiteRT（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/export-convert-litert.html)
* [Supported LiteRT operators（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/supported-litert-operators.html)
* [LiteRT 量子化（Post-training quantization）](https://ai.google.dev/edge/litert/models/post_training_quantization)
* [LiteRT シグネチャ](https://ai.google.dev/edge/litert/models/signatures)
* [Imagenette（fast.ai）](https://github.com/fastai/imagenette)
* [検証リポジトリ](https://github.com/ayutaz/unity-ai-inference-benchmark)
