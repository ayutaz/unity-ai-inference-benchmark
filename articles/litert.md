# Unity Sentis 2.6でLiteRT（TensorFlow Lite）モデルを直接動かす

## 初めに

Unity の推論エンジン Sentis（`com.unity.ai.inference`）は、2.4 から LiteRT（旧 TensorFlow Lite）の `.tflite` ファイルを
直接インポートできるようになりました。TensorFlow / Keras のモデルを ONNX に変換せずに Unity で使えます。

今回は Unity 6.7 + Sentis 2.6.1 で、`.tflite` の直接インポートを試します。FP32 / FP16 に加えて、量子化した `.tflite`（Dynamic Range / Full INT8）も入れてみました。
同じ Keras モデルを ONNX にしたものと、LiteRT 自体で実行した結果（ai-edge-litert）とも比べています。

- https://github.com/ayutaz/unity-ai-inference-benchmark

結果の要点は次のとおりです。

- FP32 / FP16 の `.tflite` は問題なく動きます。6 モデルすべてでインポートと CPU 推論ができ、LiteRT との最大絶対誤差は 1e-5 以下でした。
  実画像 100 枚でも全画像で Keras と同じクラスを返しました。
- 同じ Keras モデルを tf2onnx で ONNX にするより速いです。MobileNetV3 は Player で 6.4 ms 対 11.3 ms でした。
- 量子化した `.tflite`（Dynamic Range / Full INT8）は、ほぼすべて動きません。FP16 も重みは float32 に戻されるので、軽くも速くもなりません。
- 複数シグネチャの `.tflite` で 2 つ目以降のシグネチャを選ぶと、警告だけ出て間違った出力が返ります。

なお、GPU（GPUCompute）は検証時に VRAM が空いておらず、実 GPU で動かせなかったため測っていません。CPU の結果だけです。

## 開発環境

| 項目 | 環境 |
|---|---|
| OS | Windows 11 |
| Unity | 6000.7.0f1（Unity 6.7） |
| Sentis | `com.unity.ai.inference` 2.6.1 |
| Python | 3.14（uv） |
| TensorFlow / Keras | 2.22.0 / 3.16.0 |
| LiteRT（Python） | ai-edge-litert 2.4.1 |
| tf2onnx / ONNX Runtime | 1.17.0 / 1.32.0（比較用） |
| CPU | Ryzen 9 5900X |

## `.tflite` の書き出しと Unity での読み込み

### ONNX 経由との違い

| 観点 | `.tflite` | `.onnx` |
|---|---|---|
| 変換 | TFLiteConverter（TensorFlow 公式） | tf2onnx（コミュニティ製） |
| テンソルの並び | NHWC。Sentis がインポート時に NCHW へ並べ替える | NCHW（tf2onnx が Transpose を入れる） |
| 量子化 | FP16 / INT8 などを `.tflite` に焼き込める | — |
| 入出力の選択 | シグネチャで選ぶ（インポート設定） | グラフの入出力そのもの |

### Keras 側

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
int8 = c.convert()
```

### Unity 側

推論コードは ONNX / `.pt2` と同じです。

```csharp
var model = ModelLoader.Load(modelAsset);          // .tflite も ModelAsset
using var input = new Tensor<float>(model.inputs[0].shape.ToTensorShape());
using var worker = new Worker(model, BackendType.CPU);
worker.Schedule(input);
var output = (worker.PeekOutput() as Tensor<float>).DownloadToArray();
```

入力は `.tflite` と同じ NHWC の形状（例: `(1, 224, 224, 3)`）のまま渡します。並べ替えは Sentis の内部で行われます。

### 検証方法

| 項目 | 内容 |
|---|---|
| モデル | Linear+ReLU、MLP、CNN（BN 付き）、MobileNetV2 / MobileNetV3-Small（Keras Applications 学習済み）、EfficientNet-Lite0（構造を再現しランダム初期化） |
| 比較するもの | `.tflite`（FP32 / FP16 / Dynamic Range / Full INT8）と、同じ重みの ONNX（tf2onnx, opset 17） |
| 誤差 | 乱数入力での Keras・LiteRT との最大絶対誤差。分類モデルは実画像 100 枚での Top-1 も確認 |
| 速度 | CPU バックエンド、batch 1。`Schedule()` から出力の `DownloadToArray()` までの p50（Warmup 20 回、100 回 × 5 試行） |
| 実行環境 | Unity Editor と Windows の Standalone Player（IL2CPP、Release ビルド） |

## 結果: インポートできるか

✅ = インポートと CPU 推論に成功、⚠️ = インポートは成功したが推論で失敗、❌ = インポート失敗。

| model | FP32 | FP16 | Dynamic Range | Full INT8 | ONNX |
|---|---|---|---|---|---|
| linear_relu | ✅ | ✅ | ✅（※） | ❌ | ✅ |
| mlp | ✅ | ✅ | ❌ | ❌ | ✅ |
| cnn | ✅ | ✅ | ⚠️ | ❌ | ✅ |
| mobilenet_v2 | ✅ | ✅ | ❌ | ❌ | ✅ |
| mobilenet_v3_small | ✅ | ✅ | ⚠️ | ❌ | ✅ |
| efficientnet_lite0 | ✅ | ✅ | ❌ | ❌ | ✅ |

※ `linear_relu` の Dynamic Range は、重みが小さい（128 要素）ため量子化されず、実質 FP32 のままでした。
今回の変換経路では、1024 要素以上の重みだけが INT8 になっていました。

FP32 / FP16 はすべて動きましたが、量子化した `.tflite` は実質すべて失敗しました。

### 量子化した `.tflite` が動かない理由

| 種類 | エラー |
|---|---|
| Full INT8 | `Model contains unsupported operator(s): QUANTIZE`（入口の float → int8 変換）。入出力も int8 にした場合は、下の `FULLY_CONNECTED` と同じエラー |
| Dynamic Range | `FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float`。CNN / MobileNetV3 はインポートが通るが、推論時に `Conv.Execute` で `NullReferenceException` |

Sentis のソースを追うと、どれも「INT8 の重みが、スケールなしの Int 型として取り込まれる」ことが原因でした。

- インポーターは INT8 の定数を Int 型として読み、量子化パラメータ（scale / zero_point）を読みません。`QUANTIZE` は未実装です。
- `FULLY_CONNECTED` は重みが Float であることを確認するので、インポート時にエラーになります。
- `CONV_2D` は重みの型を確認しないのでインポートは通りますが、推論時に重みを float として取り出そうとして null になり、例外になります。

FP16 の `.tflite` はインポートでき推論も正しいですが、重みはインポート時に float32 に戻されます。
インポート後のサイズは FP32 と同じ（MobileNetV2 で 13.3MB）で、速度も変わりません。小さくなるのはファイルだけです。

参考に、量子化した `.tflite` を LiteRT 自体で実行したときの実画像 100 枚での正解率は、MobileNetV2 で Dynamic Range / Full INT8 とも 0.70、
MobileNetV3 で 0.70 / 0.28 でした（FP32 は 0.72 / 0.74）。Sentis で動けば使えるモデルもあるだけに、残念なところです。

## 結果: 精度と速度

### 数値誤差

乱数入力での最大絶対誤差です。「vs LiteRT」は同じ `.tflite` を LiteRT で実行した出力との差です。

| model | FP32 vs Keras | FP32 vs LiteRT | FP16 vs Keras | FP16 vs LiteRT | ONNX vs Keras |
|---|---|---|---|---|---|
| linear_relu | 0 | 0 | 3.3e-4 | 0 | 0 |
| mlp | 0 | 0 | 4.5e-4 | 0 | 0 |
| cnn | 1.5e-7 | 1.2e-7 | 1.7e-4 | 1.8e-7 | 1.2e-7 |
| mobilenet_v2 | 5.7e-7 | 6.0e-7 | 9.0e-4 | 1.5e-6 | 1.2e-6 |
| mobilenet_v3_small | 5.1e-7 | 3.4e-7 | 2.5e-3 | 2.8e-7 | 6.2e-7 |
| efficientnet_lite0 | 9.8e-6 | 9.2e-6 | 1.4e-2 | 9.8e-6 | 8.1e-6 |

FP16 は Keras（FP32）とは重みの丸め分だけずれますが、LiteRT の FP16 実行とは FP32 と同じ水準で一致しました。

分類モデルは、実画像（Imagenette の val から 10 クラス × 10 枚 = 100 枚）でも確かめました。

| model | 形式 | Top-1 正解率 | Keras と同じクラス |
|---|---|---|---|
| mobilenet_v2 | Keras | 0.72 | - |
| mobilenet_v2 | `.tflite` FP32 / FP16 | 0.72 | 100/100 |
| mobilenet_v2 | `.onnx` FP32 | 0.72 | 100/100 |
| mobilenet_v3_small | Keras | 0.74 | - |
| mobilenet_v3_small | `.tflite` FP32 / FP16 | 0.74 | 100/100 |
| mobilenet_v3_small | `.onnx` FP32 | 0.74 | 100/100 |

FP32 / FP16 の `.tflite` は、100 枚すべてで Keras と同じクラスを返しました。Editor と Player の結果も一致しています。

### 推論時間

CPU バックエンド、batch 1 の p50 です。

| model | `.tflite` Editor | `.onnx` Editor | `.tflite` Player | `.onnx` Player | Sentis レイヤー数（tflite / onnx） |
|---|---|---|---|---|---|
| linear_relu | 0.063 ms | 0.042 ms | 0.021 ms | 0.016 ms | 2 / 2 |
| mlp | 0.17 ms | 0.16 ms | 0.064 ms | 0.060 ms | 5 / 5 |
| cnn | 0.46 ms | 0.42 ms | 0.29 ms | 0.29 ms | 9 / 9 |
| mobilenet_v2 | 24.4 ms | 28.3 ms | 18.1 ms | 26.3 ms | 102 / 140 |
| mobilenet_v3_small | 8.7 ms | 15.5 ms | 6.4 ms | 11.3 ms | 120 / 205 |
| efficientnet_lite0 | 29.2 ms | 31.1 ms | 17.5 ms | 18.3 ms | 95 / 127 |

![LiteRT: Player での CPU 推論時間](../results/figures/latency_litert_CPU_player.png)

大きなモデルでは `.tflite` の方が速く、MobileNetV3 は ONNX の約 1.8 倍の速さでした。
インポート後のレイヤーを比べると、`.tflite` は `HardSwish` 19 個・`Relu6` 9 個がそのまま 1 レイヤーになっています。
tf2onnx 経由では hard-swish が `ScalarMad`・`Clip`・`Mul` に分解され、`Pad` も入って 205 レイヤーになっていました。
変換器が演算をまとめて書き出すかどうかが、そのまま Sentis での速さの差になっています。

インポート時間は ONNX と同程度でした（MobileNetV2 で 0.62 s 対 1.0 s）。

## 注意: 複数シグネチャ

TFLiteConverter に 2 つのシグネチャ（`classify`: softmax 出力、`embed`: 特徴量出力）を持たせた `.tflite` を作り、
インポート設定でシグネチャを切り替えました。

| 選択したシグネチャ | インポート | 出力 | LiteRT との一致 |
|---|---|---|---|
| 既定（未選択） | ✅（警告あり） | `probs` (1, 4) | ✅ |
| `classify` | ✅（警告あり） | `probs` (1, 4) | ✅ |
| `embed` | ✅（警告あり） | `features` (8, 16) | ❌ 形状が違う（本来は (1, 8)） |

警告はどれも `Multiple subgraphs are not supported. Using the first subgraph.` でした。

TFLiteConverter はシグネチャごとに別のサブグラフを作ります（`classify` → Subgraph#0、`embed` → Subgraph#1）。
Sentis は常に Subgraph#0 だけを変換しますが、入出力の対応付けには選んだシグネチャのテンソル番号をそのまま使います。
そのため `embed` を選ぶと、Subgraph#0 の重み定数が出力として返ってきます。

ドキュメントには「シグネチャに対応」とありますが、実質的に最初のシグネチャしか使えません。使いたいシグネチャごとに、別の `.tflite` として変換しておくのが安全です。

## まとめ

FP32 / FP16 の `.tflite` は、Keras / TensorFlow のモデルを ONNX に変換せずに Unity で動かす手段として十分に使えます。
LiteRT と 1e-5 以下で一致し、tf2onnx 経由より速いモデルもありました。

一方で、LiteRT の強みである量子化モデルは Sentis 2.6.1 では動きません。現時点では次の使い方になります。

- FP32（または FP16）の `.tflite` を用意してインポートする
- シグネチャが複数あるモデルは、シグネチャごとに別ファイルへ変換する

量子化した `.tflite` の代わりに、読み込み後に Sentis 側で重みを量子化する方法（Float16 / Uint8）もあります。こちらは別の記事にまとめました。

## 参考

* [Sentis ドキュメント](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/index.html)
* [Export and convert a file to LiteRT（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/export-convert-litert.html)
* [Supported LiteRT operators（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/supported-litert-operators.html)
* [Import settings for LiteRT models（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/litert-import-settings.html)
* [LiteRT 量子化（Post-training quantization）](https://ai.google.dev/edge/litert/models/post_training_quantization)
* [LiteRT シグネチャ](https://ai.google.dev/edge/litert/models/signatures)
* [Imagenette（fast.ai）](https://github.com/fastai/imagenette)
* [検証リポジトリ](https://github.com/ayutaz/unity-ai-inference-benchmark)
