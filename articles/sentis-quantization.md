# Unity Sentis 2.6の重み量子化（Float16 / Uint8）を検証する

## 初めに

以前 ZipVoice を Unity で動かしたときに、モデルが大きいので量子化が必要になりそうだと書きました。

- [高速・高品質なゼロショットTTS「ZipVoice」をUnity AI Inference Engineで動かす](https://ayousanz.hatenadiary.jp/entry/2026/01/12/160114)

Sentis には、読み込んだモデルの重みを Float16 / Uint8 に量子化する `ModelQuantizer` があります。
今回は Unity 6.7 + Sentis 2.6.1 で、この量子化を画像分類モデルにかけて、サイズ・速度・精度がどう変わるかを確かめました。

モデルは、別の記事で試した `.pt2`（PyTorch）と `.tflite`（LiteRT）から読み込んだものを使っています。

- （`.pt2` の記事へのリンク）
- （`.tflite` の記事へのリンク）

検証に使ったコードはすべて GitHub に置いています。

- https://github.com/ayutaz/unity-ai-inference-benchmark

結果の要点は次のとおりです。

- サイズは Float16 で 1/2、Uint8 で 1/4 になります。
- CPU では速くなりません。実行のたびに重みを float32 に戻す処理が入るため、ほとんどのモデルで遅くなりました（ResNet18 は FP32 の 22.4 ms が Uint8 で 34.9 ms）。
- Float16 は実画像 100 枚で予測がほぼ変わりませんでした。
- Uint8 は MobileNet 系で予測が崩れました。MobileNetV3 の正解率は 0.70 から 0.01 に落ちます。乱数入力の誤差だけでは気づけない崩れ方でした。
- 原因は、Uint8 がテンソル全体で 1 つのスケールを使うことです。BN を畳み込んだ最初の Conv で、小さいチャネルの重みがほぼ 0 に潰れます。

なお、GPU（GPUCompute）は検証時に VRAM が空いておらず、実 GPU で動かせなかったため測っていません。CPU の結果だけです。

## 開発環境

| 項目 | 環境 |
|---|---|
| OS | Windows 11 |
| Unity | 6000.7.0f1（Unity 6.7） |
| Sentis | `com.unity.ai.inference` 2.6.1 |
| Python | 3.14（uv） |
| PyTorch | 2.9.1+cpu |
| TensorFlow / Keras | 2.22.0 / 3.16.0 |
| CPU | Ryzen 9 5900X |

## 量子化のやり方

`ModelQuantizer.QuantizeWeights` に量子化の種類を渡します。

```csharp
using System.IO;
using Unity.InferenceEngine;

var model = ModelLoader.Load(modelAsset);
ModelQuantizer.QuantizeWeights(QuantizationType.Uint8, ref model);   // または QuantizationType.Float16

// 量子化したモデルは一度保存して読み直す
using var stream = new MemoryStream();
ModelWriter.Save(stream, model);
stream.Position = 0;
model = ModelLoader.Load(stream);

using var worker = new Worker(model, BackendType.CPU);
```

注意点として、`QuantizeWeights` した直後の `Model` をそのまま `Worker` に渡すと、推論時に例外になりました
（Float16 は `KeyNotFoundException`、Uint8 は `DequantizeUint8.Execute` で `NullReferenceException`）。
公式ドキュメントの手順どおり `ModelWriter.Save` → `ModelLoader.Load` を挟むと正しく動きます。
実際には Editor で量子化したモデルをファイルに保存しておき、それを使うのが普通の使い方だと思います。

### 何をしているか

ソース（`Runtime/Core/Quantization/QuantizeConstantsPass.cs`）を見ると、量子化されるのは
`Conv` / `ConvTranspose` / `Gather` / `Dense` / `MatMul` / `MatMul2D` の定数入力（重みと bias）です。
量子化した定数の後ろには、float32 に戻すレイヤーが 1 つずつ入ります。

| 種類 | 保存する型 | 戻すレイヤー |
|---|---|---|
| Float16 | 16 bit | `Cast` |
| Uint8 | 8 bit（scale / zero_point はテンソルごとに 1 つ） | `DequantizeUint8` |

Uint8 のスケールは、テンソル全体の最小値・最大値から次のように決めています（per-tensor の非対称量子化）。

```csharp
float scale = (Mathf.Max(0, maxValue) - Mathf.Min(0, minValue)) / 255f;
byte zeroPoint = (byte)Mathf.RoundToInt(Mathf.Clamp(-minValue / scale, 0, 255));
```

出力チャネルごとにスケールを持つ設定（per-channel）はありません。これが後で効いてきます。

### 検証方法

| 項目 | 内容 |
|---|---|
| モデル | `.pt2`: ResNet18 / MobileNetV3-Small（torchvision 学習済み）、Transformer Encoder（2 層）<br>`.tflite`: MobileNetV2 / MobileNetV3-Small（Keras Applications 学習済み）、EfficientNet-Lite0（ランダム初期化） |
| 比較 | FP32 のまま / Float16 / Uint8 |
| 速度 | CPU バックエンド、batch 1。`Schedule()` から出力の `DownloadToArray()` までの p50（Warmup 20 回、100 回 × 5 試行） |
| 精度 | 乱数入力での最大絶対誤差と、実画像 100 枚（Imagenette の val から 10 クラス × 10 枚）での Top-1 |
| 実行環境 | Unity Editor と Windows の Standalone Player（IL2CPP、Release ビルド） |

## 結果: サイズと速度

速度は Standalone Player での値です。

| model | 形式 | サイズ FP32 / Float16 / Uint8 | 速度 FP32 / Float16 / Uint8 | レイヤー数 FP32 → 量子化後 |
|---|---|---|---|---|
| resnet18 | `.pt2` | 44.6 / 22.3 / 11.2 MB | 22.4 / 39.6 / 34.9 ms | 46 → 87 |
| mobilenet_v3_small | `.pt2` | 9.7 / 4.9 / 2.5 MB | 9.7 / 11.4 / 11.0 ms | 201 → 307 |
| transformer | `.pt2` | 0.29 / 0.16 / 0.10 MB | 1.37 / 1.48 / 1.40 ms | 123 → 132 |
| mobilenet_v2 | `.tflite` | 13.3 / 6.7 / 3.4 MB | 18.1 / 22.6 / 24.2 ms | 102 → 208 |
| mobilenet_v3_small | `.tflite` | 9.7 / 4.9 / 2.5 MB | 6.4 / 10.4 / 8.7 ms | 120 → 228 |
| efficientnet_lite0 | `.tflite` | 17.7 / 8.9 / 4.5 MB | 17.5 / 22.0 / 20.3 ms | 95 → 194 |

サイズはドキュメントどおり 1/2・1/4 になりました。ビルドサイズやメモリを減らす目的には使えます。

一方、速度は FP32 より速くなったモデルはありませんでした。量子化した定数ごとに float32 へ戻すレイヤーが入るので、
Conv が多いモデルではレイヤー数がほぼ 2 倍になります（MobileNetV2 で 102 → 208）。ResNet18 は 1.6〜1.8 倍の時間がかかりました。
Editor でも同じ傾向でした（ResNet18 で 25.4 → 45.9 / 41.8 ms）。

## 結果: 実画像での精度

乱数入力での誤差と、実画像 100 枚での Top-1 を並べます。誤差は、`.pt2` は PyTorch の logits との差、`.tflite` は Keras の softmax 出力との差です。

| model | 形式 | 乱数入力の誤差 Float16 / Uint8 | Top-1 正解率 FP32 / Float16 / Uint8 | 元のモデルと同じクラス Float16 / Uint8 |
|---|---|---|---|---|
| resnet18 | `.pt2` | 7.5e-3 / 0.69 | 0.72 / 0.72 / 0.70 | 100 / 95 |
| mobilenet_v3_small | `.pt2` | 3.3e-2 / 5.1 | 0.70 / 0.70 / 0.01 | 100 / 1 |
| mobilenet_v2 | `.tflite` | 1.1e-3 / 0.17 | 0.72 / 0.72 / 0.01 | 100 / 1 |
| mobilenet_v3_small | `.tflite` | 1.9e-3 / 0.13 | 0.74 / 0.74 / 0.00 | 100 / 0 |
| efficientnet_lite0 | `.tflite` | 1.4e-2 / 0.24 | - | 98 / 83 |

（EfficientNet-Lite0 はランダム初期化なので正解率は出していません。）

Float16 は、どのモデルでも予測がほぼ変わりませんでした。

Uint8 は、ResNet18 では正解率がほぼ変わらなかった一方、MobileNet 系はほぼすべての画像で予測が変わりました。
`.tflite` の MobileNetV2 / V3 は、乱数入力の誤差が 0.1〜0.2（softmax の確率の差）で、表だけ見ると使えそうに見えます。
実画像で確かめて初めて、ほぼ全滅していることが分かりました。

Editor と Player の結果は全項目で一致しました。

## Uint8 で MobileNet が崩れる理由

ポイントは 2 つです。

1. Uint8 はテンソル全体で 1 つのスケールを使う（per-tensor）
2. インポートしたグラフには BatchNormalization 層がない。BN は直前の Conv の重みに畳み込まれている

BN を畳み込むと、Conv の重みには BN のスケール（γ / σ）が出力チャネルごとに掛かります。
チャネルによって掛かる値が大きく違うと、1 つの Conv の中で重みの大きさがチャネルごとに大きくばらつきます。

これを確かめるため、Sentis と同じ「BN を畳み込み → per-tensor の uint8」を PyTorch で再現しました（`python/pytorch/sentis_uint8.py`）。

| model | 条件 | Top-1 正解率 | 元のモデルと同じクラス |
|---|---|---|---|
| resnet18 | FP32 | 0.72 | 100/100 |
| resnet18 | 全層 per-tensor の uint8（Sentis と同じ） | 0.70 | 95/100 |
| resnet18 | 全層 per-channel の uint8 | 0.70 | 96/100 |
| mobilenet_v3_small | FP32 | 0.70 | 100/100 |
| mobilenet_v3_small | 全層 per-tensor の uint8（Sentis と同じ） | 0.01 | 1/100 |
| mobilenet_v3_small | 最初の Conv（`features.0.0`）だけ per-tensor の uint8 | 0.02 | 1/100 |
| mobilenet_v3_small | 全層 per-channel の uint8 | 0.64 | 85/100 |

再現した結果は Unity（Sentis）と同じ数字になりました。そして、MobileNetV3 は最初の Conv 1 層を量子化するだけで崩れます。

この層の重みを、出力チャネルごとの最大絶対値で見ると次のとおりです。

| model | 最初の Conv | チャネルごとの最大絶対値（中央値） | 最大 |
|---|---|---|---|
| resnet18 | `conv1` | 0.058 | 0.39 |
| mobilenet_v3_small | `features.0.0` | 0.19 | 17.5 |

MobileNetV3 では、一番大きいチャネルの重みが中央値の約 90 倍あります。テンソル全体で 1 つのスケールにすると、
1 段の幅が約 0.07（17.5 / 255）以上になり、半数のチャネル（最大でも 0.19 以下）の重みは 0 か数段に丸められてしまいます。
最初の層で入力の情報が失われるので、後ろの層が正しくても予測は戻りません。

ResNet18 は中央値と最大の差が 7 倍程度なので、per-tensor でも崩れませんでした。
per-channel にすると MobileNetV3 も 0.64 まで戻るので、Sentis に per-channel の設定があれば使える可能性はあります。

なお、PyTorch で再現したのは ResNet18 と MobileNetV3 です。Keras の MobileNetV2 / V3 も BN を含む同じ構造なので同じ原因と考えられますが、個別には確かめていません。

## まとめ

Sentis の重み量子化は、サイズを減らす手段としては使えますが、CPU での速度は上がりませんでした。精度はモデルによって大きく違います。

- 使うなら Float16。サイズが半分になり、予測はほぼ変わらない
- Uint8 は、実データで正解率を確かめてから使う。BN を含む MobileNet 系は崩れた
- 速くする目的には使えない（CPU では遅くなる）
- 乱数入力の誤差だけで判断しない

## 参考

* [Quantize a Model（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/quantize-a-model.html)
* [Sentis ドキュメント](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/index.html)
* [Imagenette（fast.ai）](https://github.com/fastai/imagenette)
* [高速・高品質なゼロショットTTS「ZipVoice」をUnity AI Inference Engineで動かす](https://ayousanz.hatenadiary.jp/entry/2026/01/12/160114)
* [検証リポジトリ](https://github.com/ayutaz/unity-ai-inference-benchmark)
