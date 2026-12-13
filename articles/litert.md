# UnityでLiteRT（TensorFlow Lite）モデルを直接動かす【Sentis 2.6】

## 初めに

Unity の推論エンジン Sentis（`com.unity.ai.inference`）は、2.4 から LiteRT（旧 TensorFlow Lite）の `.tflite` ファイルを
直接インポートできるようになりました。TensorFlow / Keras のモデルを ONNX に変換せずに Unity で使えます。

本記事では Unity 6.7 + Sentis 2.6.1 で、`.tflite` の直接インポートを FP32 / FP16 / Dynamic Range 量子化 / Full INT8
の 5 種類の精度で検証します。同じ Keras モデルを ONNX にしたものと、LiteRT ネイティブ実行（ai-edge-litert）とも比べました。
量子化モデルは「インポートできたか」と「低精度で速くなったか」を分けて評価しています。

- https://github.com/ayutaz/unity-ai-inference-benchmark

今回の結果の要点は次のとおりです。

- FP32 / FP16 の `.tflite` は実用レベルで動きます。6 モデル（Linear+ReLU / MLP / CNN / MobileNetV2 / MobileNetV3-Small / EfficientNet-Lite0）
  すべてがインポート・CPU 推論でき、LiteRT ネイティブ実行との最大絶対誤差は 1e-5 以下でした。
- 同じ Keras モデルを tf2onnx で ONNX にするより速いです。MobileNetV3 は 8.7 ms 対 15.5 ms でした。
  `.tflite` の方が演算がまとまっていて（`HardSwish` や `Relu6` が 1 レイヤーになる）、Sentis のレイヤー数が少なくなります。
- 量子化モデル（Dynamic Range / Full INT8）は、ほぼすべて動きません。`QUANTIZE` が未対応、INT8 の重みを持つ
  `FULLY_CONNECTED` / `CONV_2D` が扱えない、のどちらかで失敗しました。FP16 も重みは float32 に戻されるので、軽くも速くもなりません。
- 複数シグネチャの `.tflite` は、2 つ目以降のシグネチャを選ぶと間違った出力が返ります（警告のみ）。
- 実画像 100 枚（Imagenette）では、FP32 / FP16 の `.tflite` は全画像で Keras と同じクラスを返しました。量子化の代わりに
  Sentis の Uint8 で重みを量子化すると、MobileNetV2 / V3 の正解率は 1% 以下まで落ちました。乱数入力の誤差（0.1〜0.2）からは見えなかった問題です。
- GPU（GPUCompute）は、検証時に GPU の VRAM が枯渇していて Unity が実 GPU を使えなかったため未計測です（後述）。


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

## 検証方法

| 測定条件 | 内容 |
|---|---|
| モデル | Linear+ReLU、MLP、CNN（BN 付き）、MobileNetV2 / MobileNetV3-Small（Keras Applications 学習済み）、EfficientNet-Lite0（構造を再現しランダム初期化） |
| バリアント | `fp32`、`fp16`、`dynamic_range`、`int8_float_io`、`int8_int8_io`、同じ重みの `onnx_fp32`（tf2onnx, opset 17） |
| 参照 | Keras（FP32）と LiteRT ネイティブ（ai-edge-litert の `Interpreter`、各バリアントそのもの）の出力 |
| 入力 | seed 42 の乱数（同じ `.npy` を Keras / LiteRT / ONNX Runtime / Unity で共有） |
| 計測 | Unity Editor、CPU バックエンド。Warmup 20 回、100 回 × 独立試行 5 回（試行ごとに Worker を作り直す） |
| 推論時間 | 入力を設定済みの Worker で `Schedule()` → 全出力を `DownloadToArray()` するまでの p50 |

EfficientNet-Lite0 は Keras Applications にないため、公式実装の構成（ReLU6、SE なし）を再現してランダム初期化しました。
ランダム初期化のままだと BN の統計が恒等のため出力が 1e-11 程度に潰れ、誤差の比較ができませんでした。
そこで、乱数入力で各 BN の入力統計を測って moving mean / variance に設定しています。

## 結果1: インポートできるか

✅ = インポートと CPU 推論に成功、⚠️ = インポートは成功したが推論で失敗、❌ = インポート失敗。

| model | fp32 | fp16 | dynamic_range | int8_float_io | int8_int8_io | onnx_fp32 |
|---|---|---|---|---|---|---|
| linear_relu | ✅ | ✅ | ✅（※） | ❌ | ❌ | ✅ |
| mlp | ✅ | ✅ | ❌ | ❌ | ❌ | ✅ |
| cnn | ✅ | ✅ | ⚠️ | ❌ | ❌ | ✅ |
| mobilenet_v2 | ✅ | ✅ | ❌ | ❌ | ❌ | ✅ |
| mobilenet_v3_small | ✅ | ✅ | ⚠️ | ❌ | ❌ | ✅ |
| efficientnet_lite0 | ✅ | ✅ | ❌ | ❌ | ❌ | ✅ |

※ `linear_relu` の `dynamic_range` は、変換後も INT8 のテンソルを含んでいませんでした。実質 FP32 なので動いています。
TFLiteConverter の Dynamic Range 量子化は、小さな重みを量子化しません。Dense の重みの要素数を変えて確かめると、
今回の変換経路（Keras → SavedModel → `from_saved_model`）では、1024 要素以上が INT8、1023 要素以下は float32 のままでした。
`linear_relu` の重みは 16×8=128 要素です。CNN の分類ヘッド（64×10=640 要素）も float32 のままで、畳み込みの重み（4,608 要素以上）だけが INT8 になっています。
なお、`from_concrete_functions` で変換した場合は、試した範囲（1,025 要素まで）ではどれも量子化されず、変換の経路でも結果が変わりました。

### 量子化モデルが失敗する理由

| バリアント | エラー |
|---|---|
| `int8_float_io` | `Model contains unsupported operator(s): QUANTIZE`（入口の float → int8 変換） |
| `int8_int8_io` | `FULLY_CONNECTED: LiteRT Operator is not supported with type Int. Expected type: Float`、MobileNetV3 は `MUL` の変換中に `NullReferenceException` |
| `dynamic_range` | 上と同じ `FULLY_CONNECTED ... type Int` でインポート失敗。CNN / MobileNetV3 はインポートが通るが、推論時に `Conv.Execute` で `NullReferenceException` |

Sentis のソースを追うと、3 種類の失敗はどれも「INT8 のテンソルが、スケールなしの Int 型として取り込まれる」ことから説明できました。

1. 取り込み: `LiteRTTensorExtensions` は INT8 の定数を `ConstantTensor.IntFromInt8` で Int 型として読みます。
   量子化パラメータ（scale / zero_point）を読む処理は、インポーターにありませんでした。`QUANTIZE` は未実装（`WarnOpNotImplemented`）で、
   `DEQUANTIZE` は入力が float であることを確認したうえで `Identity` に変換されます（FP16 の展開にだけ使える作り）。
2. `FULLY_CONNECTED`: 重みが Float であることを `AssertType` で確認するので、INT8 の重みはインポート時にエラーになります。
3. `CONV_2D`: 重みの型を確認しないので、インポートは通ります。しかし推論時の `Conv.Execute` は、重みを
   `ctx.storage.GetTensor(...) as Tensor<float>` で取り出します。Int のテンソルなので結果が null になり、`NullReferenceException` になります。
   DRQ の CNN / MobileNetV3 が「インポートは成功、推論で失敗」になるのはこのためです（MobileNetV3 には FC がなく、CNN の FC は重みが 640 要素なので float32 のまま残る）。
4. MobileNetV3 の `MUL`: 最初の `MUL` は、SE ブロックの hard-sigmoid で「活性値 [1,1,1,16] × int8 のスカラー定数（1/6）」を計算する箇所でした。
   `Conv` の形状推論は入力の型にかかわらず float を返すため、活性値側は float、定数側は Int として扱われます。`Mul.InferPartial` は
   一方の型に合わせてもう一方を `as PartialTensor<float>` で取り出すので、結果が null になり、インポート中に `NullReferenceException` が出ます。

「インポートできた」と「量子化で速くなった」は別物です。FP16 の `.tflite` はインポートでき推論も正しいですが、
FLOAT16 の重みはインポート時に float32 に展開されます。インポート後のサイズは FP32 と同じで（MobileNetV2 で 13.3MB）、
速度も変わりません。ファイルサイズ（6.7MB）が半分になるだけです。

## 結果2: 数値誤差

CPU バックエンドでの最大絶対誤差です。「vs LiteRT」は同じ `.tflite` を LiteRT ネイティブで実行した出力との差です。

| model | fp32 vs Keras | fp32 vs LiteRT | fp16 vs Keras | fp16 vs LiteRT | onnx_fp32 vs Keras |
|---|---|---|---|---|---|
| linear_relu | 0 | 0 | 3.3e-4 | 0 | 0 |
| mlp | 0 | 0 | 4.5e-4 | 0 | 0 |
| cnn | 1.5e-7 | 1.2e-7 | 1.7e-4 | 1.8e-7 | 1.2e-7 |
| mobilenet_v2 | 5.7e-7 | 6.0e-7 | 9.0e-4 | 1.5e-6 | 1.2e-6 |
| mobilenet_v3_small | 5.1e-7 | 3.4e-7 | 2.5e-3 | 2.8e-7 | 6.2e-7 |
| efficientnet_lite0 | 9.8e-6 | 9.2e-6 | 1.4e-2 | 9.8e-6 | 8.1e-6 |

FP16 の `.tflite` は、Keras（FP32）とは重みの丸め分だけずれます。一方、LiteRT の FP16 実行とは FP32 と同じ水準で一致しました。
重みを float16 で丸めてから float32 で計算する点まで、LiteRT と同じ動作を再現しています。

MobileNetV3 の FP16 は Top-1 が Keras と一致しませんでした。入力がノイズ 1 件で、Keras の出力（softmax）の 1 位と 2 位の差が
3.1e-3 しかないためです。FP16 の誤差（2.5e-3）で順位が入れ替わりました。LiteRT の FP16 実行とは Top-1 も一致しています。
実画像 100 枚では、MobileNetV3 の FP16 も全画像で Keras と同じクラスを返しました（結果9）。

![LiteRT: 最大絶対誤差](../results/figures/error_litert_editor.png)

## 結果3: 推論時間（CPU）

Unity Editor、CPU バックエンド、batch=1 の p50 です。

| model | `.tflite` fp32 | `.tflite` fp16 | `.onnx` fp32（tf2onnx） | Sentis レイヤー数（tflite / onnx） |
|---|---|---|---|---|
| linear_relu | 0.063 ms | 0.075 ms | 0.042 ms | 2 / 2 |
| mlp | 0.17 ms | 0.16 ms | 0.16 ms | 5 / 5 |
| cnn | 0.46 ms | 0.45 ms | 0.42 ms | 9 / 9 |
| mobilenet_v2 | 24.4 ms | 26.0 ms | 28.3 ms | 102 / 140 |
| mobilenet_v3_small | 8.7 ms | 7.9 ms | 15.5 ms | 120 / 205 |
| efficientnet_lite0 | 29.2 ms | 24.6 ms | 31.1 ms | 95 / 127 |

![LiteRT: CPU 推論時間](../results/figures/latency_litert_CPU_editor.png)

fp32 と fp16 はインポート後のグラフが同じ（重みが float32 に展開される）なので、両者の差はモデル形式によるものではありません（計測順やばらつきによるものと考えられます）。

大きなモデルでは `.tflite` の方が速く、特に MobileNetV3 は ONNX の約 1.8 倍の速さでした。インポート後のレイヤーを比べると、
`.tflite` は `HardSwish` 19 個・`Relu6` 9 個がそのまま 1 レイヤーになっています。tf2onnx 経由では、hard-swish が
`ScalarMad`・`Clip`・`Mul` に分解され、`Pad` も入って 205 レイヤーになっていました。LiteRT の変換器は演算をまとめた形で
書き出すので、それがそのまま Sentis での実行コストの差になっています。

## 結果4: インポート時間とサイズ

| model | ファイル fp32 / fp16 / int8 | Sentis 変換後 fp32 / fp16 | インポート p50（fp32 / onnx） |
|---|---|---|---|
| mobilenet_v2 | 13.4 / 6.7 / 3.8 MB | 13.3 / 13.3 MB | 0.62 s / 1.0 s |
| mobilenet_v3_small | 9.7 / 4.9 / 2.8 MB | 9.7 / 9.7 MB | 0.82 s / 0.56 s |
| efficientnet_lite0 | 17.7 / 8.9 / 5.0 MB | 17.7 / 17.7 MB | 1.0 s / 0.88 s |

インポート時間は ONNX と同程度でした（PyTorch の `.pt2` のような大きな差はありません）。

![LiteRT: Sentis 変換後のサイズ](../results/figures/size_litert_editor.png)

## 結果5: シグネチャ

TFLiteConverter に 2 つのシグネチャ（`classify`: softmax 出力、`embed`: 特徴量出力）を持たせた `.tflite` を作り、
インポート設定でシグネチャを切り替えました。

| 選択したシグネチャ | インポート | 出力 | LiteRT との一致 |
|---|---|---|---|
| 既定（未選択） | ✅（警告あり） | `probs` (1, 4) | ✅ 3.0e-8 |
| `classify` | ✅（警告あり） | `probs` (1, 4) | ✅ 3.0e-8 |
| `embed` | ✅（警告あり） | `features` (8, 16) | ❌ 形状が違う（本来は (1, 8)） |

警告はどれも `Multiple subgraphs are not supported. Using the first subgraph.` でした。

`tf.lite.experimental.Analyzer` で `.tflite` の中身を見ると、TFLiteConverter はシグネチャごとに別のサブグラフを作っていました
（`classify` → Subgraph#0、`embed` → Subgraph#1）。Sentis は常に Subgraph#0 だけを変換しますが、入出力の対応付けには
選んだシグネチャのテンソル番号をそのまま使います。そのため `embed` の出力テンソル番号（T#3）が Subgraph#0 の T#3
（重み定数 `matmul`、形状 [8, 16]）を指してしまい、重み定数がそのまま出力として返ります（変換後のレイヤー数は 0）。

Sentis のドキュメントには「シグネチャに対応」とありますが、TFLiteConverter で複数のシグネチャを書き出した場合は、
実質的に最初のシグネチャしか使えません。使いたいシグネチャごとに、別の `.tflite` として変換しておくのが安全です。

## 結果6: 量子化の代わりに Sentis 側で重みを量子化する

`.tflite` の量子化が使えないので、FP32 の `.tflite` を読み込んだ後に Sentis の `ModelQuantizer.QuantizeWeights` で
重みを量子化する方法も比べました（量子化後は `ModelWriter.Save` → `ModelLoader.Load` で読み直す必要があります）。

| model | FP32 サイズ / 時間 | Float16 サイズ / 時間 / 誤差 | Uint8 サイズ / 時間 / 誤差 |
|---|---|---|---|
| mobilenet_v2 | 13.3 MB / 24.4 ms | 6.7 MB / 33.8 ms / 1.1e-3 | 3.4 MB / 34.5 ms / 0.17 |
| mobilenet_v3_small | 9.7 MB / 8.7 ms | 4.9 MB / 13.9 ms / 1.9e-3 | 2.5 MB / 12.2 ms / 0.13 |
| efficientnet_lite0 | 17.7 MB / 29.2 ms | 8.9 MB / 38.2 ms / 1.4e-2 | 4.5 MB / 34.8 ms / 0.24 |

誤差は Keras（FP32）との最大絶対誤差です。サイズは 1/2・1/4 になり、ビルドサイズやメモリを減らす目的には使えます。
ただし CPU では、実行のたびに重みを float32 へ戻す処理が入るため（レイヤー数が約 2 倍になる）、推論は 2〜6 割遅くなりました。

なお、Uint8 の誤差は 0.1〜0.2（softmax の確率の差）で、この表だけ見ると使えそうに見えます。
しかし実画像で確かめると、MobileNetV2 / V3 はほぼすべての画像で予測が変わっていました（結果9）。

なお、LiteRT ネイティブ（ai-edge-litert）とは出力の一致だけを比べ、推論時間は計測していません。本記事の推論時間はすべて Unity（Sentis）上の値で、比較は Sentis 内での `.tflite` と `.onnx` の比較です。

## 結果7: 初回推論・GC・メモリ

| model | 初回推論 `.tflite` / `.onnx` | p50 | p99 |
|---|---|---|---|
| mobilenet_v2 | 37.2 / 72.7 ms | 24.4 / 28.3 ms | 45.7 / 46.9 ms |
| mobilenet_v3_small | 14.2 / 20.3 ms | 8.7 / 15.5 ms | 20.6 / 32.5 ms |
| efficientnet_lite0 | 37.7 / 43.8 ms | 29.2 / 31.1 ms | 46.7 / 50.6 ms |

初回推論は、Worker を作った直後の 1 回目の `Schedule()` から出力の取得までです（1 回だけの計測値なので、ばらつきを含みます）。

GC Alloc は、どのモデルでも `Schedule()` だけなら 0 バイトでした。`DownloadToArray()` を含めると、出力の配列分だけ確保されます
（1000 クラス出力で約 4KB）。RAM（プロセスのワーキングセット）の増減も記録しましたが、Editor 上では GC などと区別がつかず
マイナスの値も多かったため、本記事では使っていません。

Standalone Player（Release ビルド）では、出力の配列を確保しているはずの `DownloadToArray()` を含めても 0 バイトと記録されました。`ProfilerRecorder` の "GC Allocated In Frame" が Release ビルドでは値を返さないためと考えられるので、Player の GC は未計測として扱っています。

## 結果8: Standalone Player（IL2CPP）での推論時間

ここまでの数値は Unity Editor（Mono）上のものです。同じモデルを Windows の Standalone Player（IL2CPP、Release ビルド）に入れ、
同じ手順で計測しました（CPU バックエンド、batch=1 の p50）。

| model | `.tflite` fp32 Editor → Player | `.onnx` fp32 Editor → Player |
|---|---|---|
| linear_relu | 0.063 → 0.021 ms | 0.042 → 0.016 ms |
| mlp | 0.17 → 0.064 ms | 0.16 → 0.060 ms |
| cnn | 0.46 → 0.29 ms | 0.42 → 0.29 ms |
| mobilenet_v2 | 24.4 → 18.1 ms | 28.3 → 26.3 ms |
| mobilenet_v3_small | 8.7 → 6.4 ms | 15.5 → 11.3 ms |
| efficientnet_lite0 | 29.2 → 17.5 ms | 31.1 → 18.3 ms |

![LiteRT: Player での CPU 推論時間](../results/figures/latency_litert_CPU_player.png)

Player は Editor より速く、PyTorch / LiteRT の全 115 件の中央値で約半分の時間になりました。Editor では推論以外の
C# 側の処理（Mono）が重く出ていると考えられるので、実機での性能を見積もるときは Player で計測した方がよいです。

`.tflite` が tf2onnx 経由の ONNX より速い傾向は、Player でも同じでした（MobileNetV3: 6.4 ms 対 11.3 ms、MobileNetV2: 18.1 ms 対 26.3 ms）。

出力の誤差は Editor と Player で一致しました。違いが出たのは、Sentis の Uint8 量子化を実行時にかけた件だけです（差は最大 4.1e-5）。

## 結果9: 実画像での Top-1

ここまでの誤差は、乱数入力 1 件での比較でした。分類モデルの予測が実際に変わらないかを見るため、実画像でも確認しました。

| 測定条件 | 内容 |
|---|---|
| 画像 | Imagenette（ImageNet の 10 クラスのサブセット、160 px 版）の val から各クラス 10 枚、計 100 枚（seed 42 で選択） |
| 前処理 | 中央を正方形に切り出し → 224 にリサイズ（bilinear）→ [-1, 1] にスケール（MobileNet の前処理） |
| 実行 | 1 枚ずつ batch 1 で推論（Unity Editor と Player、CPU） |
| 指標 | 正解ラベルとの Top-1 正解率、Keras（FP32）・LiteRT ネイティブとの Top-1 一致数 |

100 枚なので正解率は目安です。見たいのは、Keras や LiteRT と同じクラスを返すかどうかです。

| model | variant | Top-1 正解率 | Keras との一致 | LiteRT との一致 |
|---|---|---|---|---|
| mobilenet_v2 | Keras（参照） | 0.72 | - | - |
| mobilenet_v2 | fp32 | 0.72 | 100/100 | 100/100 |
| mobilenet_v2 | fp16 | 0.72 | 100/100 | 100/100 |
| mobilenet_v2 | onnx_fp32 | 0.72 | 100/100 | - |
| mobilenet_v2 | fp32 + Sentis Float16 | 0.72 | 100/100 | 100/100 |
| mobilenet_v2 | fp32 + Sentis Uint8 | 0.01 | 1/100 | 1/100 |
| mobilenet_v3_small | Keras（参照） | 0.74 | - | - |
| mobilenet_v3_small | fp32 | 0.74 | 100/100 | 100/100 |
| mobilenet_v3_small | fp16 | 0.74 | 100/100 | 100/100 |
| mobilenet_v3_small | onnx_fp32 | 0.74 | 100/100 | - |
| mobilenet_v3_small | fp32 + Sentis Float16 | 0.74 | 100/100 | 100/100 |
| mobilenet_v3_small | fp32 + Sentis Uint8 | 0.00 | 0/100 | 0/100 |

Sentis 側の量子化の「LiteRT との一致」は、FP32 の `.tflite` を LiteRT で実行した結果との比較です。Editor と Player の結果は、全項目で一致しました。

FP32 / FP16 の `.tflite` と ONNX は、100 枚すべてで Keras と同じクラスを返しました。
ランダム初期化の EfficientNet-Lite0 は正解率を出せませんが、Keras との一致は FP32 が 100/100、FP16 が 98/100、Sentis の Uint8 が 83/100 でした。

Sentis の Uint8 量子化をかけた MobileNetV2 / V3 は、正解率が 0.01 以下になりました。
Sentis 2.6.1 の Uint8 は、重みと bias をテンソル全体で 1 つのスケールで量子化します（`QuantizeConstantsPass.cs`）。
BN を畳み込んだ Conv では出力チャネルごとに重みの大きさが大きく違うので、小さいチャネルの重みがほとんど 0 に丸められます。
PyTorch の MobileNetV3 で同じ量子化を再現すると、最初の Conv 1 層だけで正解率が 0.02 まで落ちました（詳細は PyTorch 編の記事に書きました）。

参考として、量子化した `.tflite`（Sentis では動かないもの）を LiteRT ネイティブで実行したときの正解率も載せておきます。

| model | dynamic_range（LiteRT） | int8_float_io（LiteRT） |
|---|---|---|
| mobilenet_v2 | 0.70 | 0.70 |
| mobilenet_v3_small | 0.70 | 0.28 |

MobileNetV3 の INT8 は、LiteRT 自体の実行でも正解率が大きく下がりました。今回はキャリブレーションに乱数入力を使っています。
そこで Imagenette の train 画像 100 枚（評価用の val とは別）で校正し直したところ、正解率は 0.25 から 0.56 に上がりました。
それでも FP32 の 0.74 には届きません（MobileNetV2 は乱数で校正しても実画像で校正しても 0.69 で、ほぼ下がりませんでした）。
なお、実画像で校正した MobileNetV3 は LiteRT の XNNPACK デリゲートで準備に失敗したので、この比較だけはデリゲートを使わない組み込みカーネルで揃えています。
そのため、上の表の値（XNNPACK 使用）とは少し違います（`scripts/experiments/int8_real_calibration.py`）。

## GPU（GPUCompute）について

今回の検証時は、別のプロセスが GPU の VRAM をほぼ使い切っていて（16,194 / 16,376 MiB）、D3D11 / D3D12 の
ハードウェアデバイス作成が `0x8007000E`（E_OUTOFMEMORY）で失敗しました。Unity はこの場合 Microsoft Basic Render Driver
（ソフトウェアラスタライザ）で起動するため、GPUCompute の結果は実 GPU の性能になりません。ベンチマークは実 GPU がないことを検出して
GPUCompute を実行せず「未計測」として記録しているので、本記事に GPU の数値はありません。

## `.tflite` と ONNX の使い分け

FP32 / FP16 の `.tflite` は、Keras / TensorFlow のモデルを ONNX に変換せずに Unity で動かす手段として十分に使えます。
LiteRT と 1e-5 以下で一致し、tf2onnx 経由より速いケースもありました。

一方で、LiteRT の強みである量子化モデルは Sentis 2.6.1 では動きません。モバイル向けに INT8 化した `.tflite` を
そのまま持ち込むことはできないので、次の使い分けになります。

- FP32（または FP16）の `.tflite` を用意してインポートする
- サイズを減らしたい場合は、読み込み後に Sentis の `ModelQuantizer` の Float16 で重みを量子化する（速度は上がらない）。
  Uint8 は MobileNet 系で予測が崩れたので、使う場合は実データで Top-1 を確かめる
- シグネチャが複数あるモデルは、シグネチャごとに別ファイルへ変換する

## 参考

* [Sentis（Inference Engine）ドキュメント](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/index.html)
* [Export and convert a file to LiteRT（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/export-convert-litert.html)
* [Supported LiteRT operators（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/supported-litert-operators.html)
* [Import settings for LiteRT models（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/litert-import-settings.html)
* [Quantize a Model（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/quantize-a-model.html)
* [LiteRT 量子化（Post-training quantization）](https://ai.google.dev/edge/litert/models/post_training_quantization)
* [LiteRT シグネチャ](https://ai.google.dev/edge/litert/models/signatures)
* [検証リポジトリ](https://github.com/ayutaz/unity-ai-inference-benchmark)
* [Imagenette（fast.ai）](https://github.com/fastai/imagenette)
