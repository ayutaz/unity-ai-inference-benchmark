# Unity Sentis 2.6の重み量子化（Float16 / Uint8）を検証する

## 初めに

以前 ZipVoice を Unity で動かしたときに、量子化が必要になりそうだと書きました。

- [高速・高品質なゼロショットTTS「ZipVoice」をUnity AI Inference Engineで動かす](https://ayousanz.hatenadiary.jp/entry/2026/01/12/160114)

Sentis には、読み込んだモデルの重みを Float16 / Uint8 に量子化する `ModelQuantizer` があります。
今回は Unity 6.7 + Sentis 2.6.1 で、画像分類モデルに量子化をかけて、サイズ・速度・精度がどう変わるかを確かめました。

- https://github.com/ayutaz/unity-ai-inference-benchmark

結果の要点です。

- サイズは Float16 で 1/2、Uint8 で 1/4 になります。
- CPU では速くならず、むしろ遅くなりました。
- Float16 は実画像で予測がほぼ変わりません。
- Uint8 は MobileNet 系で予測が崩れました（MobileNetV3 の正解率が 0.70 → 0.01）。

GPU は検証時に VRAM が空いておらず使えなかったため、CPU の結果だけです。

## 開発環境

- Windows 11 / Ryzen 9 5900X
- Unity 6000.7.0f1（Unity 6.7）、Sentis 2.6.1
- モデルは PyTorch 2.9.1 の `.pt2` と、Keras 3.16.0 から変換した `.tflite` から読み込み

## 量子化のやり方

```csharp
var model = ModelLoader.Load(modelAsset);
ModelQuantizer.QuantizeWeights(QuantizationType.Uint8, ref model);   // または QuantizationType.Float16

// 量子化したモデルは一度保存して読み直す
using var stream = new MemoryStream();
ModelWriter.Save(stream, model);
stream.Position = 0;
model = ModelLoader.Load(stream);
```

量子化した直後の `Model` をそのまま `Worker` に渡すと、推論時に例外になりました。
公式ドキュメントの手順どおり、`ModelWriter.Save` → `ModelLoader.Load` を挟むと動きます。

量子化されるのは、Conv / Dense / MatMul / Gather などの重みと bias です。
Uint8 は、テンソル全体の最小値・最大値から決めた 1 つのスケールで量子化します（Sentis のソース `QuantizeConstantsPass.cs`）。
チャネルごとにスケールを持つ設定（per-channel）はありません。

## 結果: サイズと速度

Windows の Standalone Player（IL2CPP）で、CPU・batch 1 の推論時間の中央値です。

| model | 形式 | サイズ FP32 / Float16 / Uint8 | 推論時間 FP32 / Float16 / Uint8 |
|---|---|---|---|
| resnet18 | `.pt2` | 44.6 / 22.3 / 11.2 MB | 22.4 / 39.6 / 34.9 ms |
| mobilenet_v3_small | `.pt2` | 9.7 / 4.9 / 2.5 MB | 9.7 / 11.4 / 11.0 ms |
| mobilenet_v2 | `.tflite` | 13.3 / 6.7 / 3.4 MB | 18.1 / 22.6 / 24.2 ms |
| mobilenet_v3_small | `.tflite` | 9.7 / 4.9 / 2.5 MB | 6.4 / 10.4 / 8.7 ms |
| efficientnet_lite0 | `.tflite` | 17.7 / 8.9 / 4.5 MB | 17.5 / 22.0 / 20.3 ms |

サイズはドキュメントどおり 1/2・1/4 になりました。一方、速くなったモデルはありません。

量子化した重みの後ろには、実行のたびに float32 へ戻すレイヤー（`Cast` / `DequantizeUint8`）が 1 つずつ入ります。
Conv が多いモデルではレイヤー数がほぼ 2 倍になり（MobileNetV2 で 102 → 208）、その分だけ遅くなっています。

## 結果: 実画像での精度

実画像 100 枚（Imagenette の val から 10 クラス × 10 枚）での Top-1 正解率です。

| model | 形式 | FP32 | Float16 | Uint8 |
|---|---|---|---|---|
| resnet18 | `.pt2` | 0.72 | 0.72 | 0.70 |
| mobilenet_v3_small | `.pt2` | 0.70 | 0.70 | 0.01 |
| mobilenet_v2 | `.tflite` | 0.72 | 0.72 | 0.01 |
| mobilenet_v3_small | `.tflite` | 0.74 | 0.74 | 0.00 |

Float16 は、どのモデルでも FP32 と同じでした。Uint8 は、ResNet18 はほぼ変わらない一方、MobileNet 系はほぼ全滅です。

ここで気をつけたいのは、乱数入力 1 件での誤差を見ただけでは気づけなかったことです。
`.tflite` の MobileNetV2 / V3 は、Uint8 の誤差が 0.1〜0.2（softmax の確率の差）で、数字だけ見ると使えそうに見えていました。

## Uint8 で MobileNet が崩れる理由

インポートしたモデルでは、BatchNormalization が直前の Conv の重みに畳み込まれています。
BN を畳み込むと、出力チャネルごとに重みの大きさが大きくばらつくことがあります。そこにテンソル全体で 1 つのスケールを使うと、小さいチャネルの重みがほぼ 0 に潰れます。

PyTorch で同じ「BN を畳み込み → テンソル全体で 1 つのスケールの uint8」を再現すると、Unity と同じ結果になりました（`python/pytorch/sentis_uint8.py`）。

| model | 条件 | Top-1 正解率 |
|---|---|---|
| mobilenet_v3_small | 全層を量子化（Sentis と同じ） | 0.01 |
| mobilenet_v3_small | 最初の Conv だけ量子化 | 0.02 |
| mobilenet_v3_small | 全層を量子化（チャネルごとのスケール） | 0.64 |
| resnet18 | 全層を量子化（Sentis と同じ） | 0.70 |

MobileNetV3 は、最初の Conv 1 層だけで崩れます。この層の重みをチャネルごとの最大絶対値で見ると、中央値 0.19 に対して最大 17.5 と約 90 倍の差がありました。
スケールが最大のチャネルに合わせて決まるので、半数のチャネルの重みは 0 か数段にしか表せません。
ResNet18 の最初の Conv は中央値 0.058・最大 0.39 と差が小さく、崩れませんでした。

チャネルごとのスケールにすれば 0.64 まで戻るので、Sentis にその設定があれば Uint8 も使える可能性があります。
現時点では、Float16 を使うか、Uint8 なら実データで正解率を確かめてから使うのがよさそうです。

## 参考

* [Quantize a Model（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/quantize-a-model.html)
* [Imagenette（fast.ai）](https://github.com/fastai/imagenette)
* [検証リポジトリ](https://github.com/ayutaz/unity-ai-inference-benchmark)
