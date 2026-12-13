# UnityでLiteRT（TensorFlow Lite）モデルを直接動かす【Sentis 2.6】

## はじめに

Unity の推論エンジン Sentis（`com.unity.ai.inference`）は、2.4 から LiteRT（旧 TensorFlow Lite）の `.tflite` ファイルを
直接インポートできるようになりました。TensorFlow / Keras のモデルを ONNX に変換せずに Unity で使えます。

本記事では Unity 6.7 + Sentis 2.6.1 で、`.tflite` の直接インポートを FP32 / FP16 / Dynamic Range 量子化 / Full INT8
の 5 種類の精度で検証します。同じ Keras モデルを ONNX にしたものと、LiteRT ネイティブ実行（ai-edge-litert）とも比べました。
量子化モデルは「インポートできたか」と「低精度で速くなったか」を分けて評価しています。

- https://github.com/ayutaz/unity-ai-inference-benchmark

<!-- RESULTS:summary -->

## 開発環境

| 項目 | バージョン |
|---|---|
| OS | Windows 11 |
| Unity | 6000.7.0f1（Unity 6.7） |
| Sentis | `com.unity.ai.inference` 2.6.1 |
| Python | 3.14（uv） |
| TensorFlow / Keras | 2.22.0 / 3.16.0 |
| LiteRT（Python） | ai-edge-litert 2.4.1 |
| tf2onnx / ONNX Runtime | 1.17.0 / 1.32.0（比較用） |
| CPU | Ryzen 9 5900X |
| GPU | RTX 4070 Ti SUPER 16GB |

## ONNX 経由との違い

| 観点 | `.tflite` | `.onnx` |
|---|---|---|
| 変換 | TFLiteConverter（TensorFlow 公式） | tf2onnx（コミュニティ製） |
| テンソルの並び | NHWC。Sentis がインポート時に NCHW へ並べ替える | NCHW（tf2onnx が Transpose を挿入） |
| 量子化 | FP16 / INT8 などを `.tflite` に焼き込める | — |
| 入出力の選択 | シグネチャで選ぶ（インポート設定） | グラフの入出力そのもの |
| 動的次元の固定 | インポート設定に無い | インポート設定で固定値に上書きできる |

`.tflite` の読み込み処理は `Editor/LiteRT/LiteRTModelConverter.cs` にあります。FlatBuffers を読み、演算ごとに
Sentis のレイヤーへ置き換えます。NHWC のテンソルは「並べ替え済みテンソル」（`PermutedFunctionalTensor`）として持ち回し、
必要なところだけ Transpose を入れる作りです。

## Keras 側: `.tflite` の書き出し

Keras 3 では `model.export()` で SavedModel を作り、`TFLiteConverter.from_saved_model` で変換するのが確実でした
（`from_concrete_functions` では INT8 のキャリブレーション時に `READ_VARIABLE` が残って失敗しました）。

```python
import tensorflow as tf

model.export("saved_model", format="tf_saved_model",
             input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32, name="input")])

def converter():
    return tf.lite.TFLiteConverter.from_saved_model("saved_model")

# FP32
fp32 = converter().convert()

# FP16（重みを float16 で保存）
c = converter()
c.optimizations = [tf.lite.Optimize.DEFAULT]
c.target_spec.supported_types = [tf.float16]
fp16 = c.convert()

# Dynamic Range 量子化（重みだけ int8）
c = converter()
c.optimizations = [tf.lite.Optimize.DEFAULT]
drq = c.convert()

# Full INT8（代表データでキャリブレーション）
c = converter()
c.optimizations = [tf.lite.Optimize.DEFAULT]
c.representative_dataset = representative_dataset   # 100 サンプル
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
int8_float_io = c.convert()
c.inference_input_type = tf.int8      # 入出力も int8 にする場合
c.inference_output_type = tf.int8
int8_int8_io = c.convert()
```

## Unity 側: 推論コード

推論コードは ONNX / `.pt2` と同じです。

```csharp
var model = ModelLoader.Load(modelAsset);          // .tflite も ModelAsset
using var input = new Tensor<float>(model.inputs[0].shape.ToTensorShape());
using var worker = new Worker(model, BackendType.GPUCompute);
worker.Schedule(input);
var output = (worker.PeekOutput() as Tensor<float>).DownloadToArray();
```

注意: 入力は `.tflite` と同じ NHWC の形状（例: `(1, 224, 224, 3)`）のまま渡します。Sentis の内部で並べ替えが入ります。

<!-- RESULTS:body -->
