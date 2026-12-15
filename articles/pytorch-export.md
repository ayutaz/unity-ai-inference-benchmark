# Unity Sentis 2.6でONNXを使わずPyTorchモデル（.pt2）を直接動かす

## 初めに

Unity の推論エンジン Sentis（`com.unity.ai.inference`）は、2.5 から PyTorch の `torch.export` で書き出した `.pt2` を
直接インポートできるようになりました。ONNX を経由せずに PyTorch のモデルを Unity へ持ち込めます。

- [What's new in Sentis 2.6（2.5 の変更点も掲載）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/whats-new.html)

今回は Unity 6.7 + Sentis 2.6.1 で、同じモデル・同じ重みの ONNX と比べながら `.pt2` がどこまで使えるかを試しました。

- https://github.com/ayutaz/unity-ai-inference-benchmark

結果の要点です。

- 静的形状の `.pt2` は問題なく動きます。7 モデルすべてで PyTorch との誤差は 1e-8〜1e-5 で、実画像 100 枚でも全画像で同じクラスを返しました。
- 動的形状の `.pt2` は、そのままではほぼ失敗します。モデルの書き方を変えれば動きます。
- 速度は ONNX と同じか遅いです。特に LSTM は ONNX の約 7 倍遅くなりました。
- FP16 / BF16 の `.pt2` は、インポート時に float32 に戻されます。

GPU は検証時に VRAM が空いておらず使えなかったため、CPU の結果だけです。

## 開発環境

- Windows 11 / Ryzen 9 5900X
- Unity 6000.7.0f1（Unity 6.7）、Sentis 2.6.1
- PyTorch 2.9.1（Sentis 2.6.1 の対応バージョン。違うバージョンで作った `.pt2` は警告が出ます）

## `.pt2` の書き出しと Unity での読み込み

公式ドキュメントの手順どおり、`torch.export` → Core ATen への分解 → 保存の順で書き出します。

```python
import torch

INT32_MIN, INT32_MAX = torch.iinfo(torch.int32).min, torch.iinfo(torch.int32).max

def clamp(a):
    return max(INT32_MIN, min(INT32_MAX, a)) if isinstance(a, int) and not isinstance(a, bool) else a

def export_pt2(model, example_inputs, path, dynamic_shapes=None):
    ep = torch.export.export(model.eval(), example_inputs, dynamic_shapes=dynamic_shapes)
    ep = ep.run_decompositions(torch.export.default_decompositions())
    for node in ep.graph_module.graph.nodes:   # int 引数を int32 の範囲に丸める
        node.args = tuple(clamp(a) for a in node.args)
    ep.graph_module.recompile()
    torch.export.save(ep, path)
```

`.pt2` をプロジェクトに置くと `ModelAsset` としてインポートされます。推論のコードは ONNX のときと同じです。

```csharp
var model = ModelLoader.Load(modelAsset);
using var input = new Tensor<float>(model.inputs[0].shape.ToTensorShape());
using var worker = new Worker(model, BackendType.CPU);
worker.Schedule(input);
var output = (worker.PeekOutput() as Tensor<float>).DownloadToArray();
```

モデルは Linear+ReLU、MLP、CNN、LSTM、Transformer、ResNet18 / MobileNetV3-Small（torchvision 学習済み）の 7 つです。
速度は Windows の Standalone Player（IL2CPP）で、CPU・batch 1 の推論時間の中央値を測りました。

## 結果: インポートできるか

| model | 静的形状 | 動的 batch | 動的 batch（回避策） | FP16 / BF16 |
|---|---|---|---|---|
| linear_relu / mlp | ✅ | ✅ | - | ✅ |
| cnn | ✅ | ❌ | ✅ | ✅ |
| lstm | ✅ | ❌ | ✅ | ✅ |
| transformer | ✅ | ❌ | ✅ | ✅ |
| resnet18 | ✅ | ❌ | ✅ | ✅ |
| mobilenet_v3_small | ✅ | ❌ | ✅ | ✅ |

静的形状ならすべて動きました。FP16 / BF16 もインポートできますが、重みは float32 に戻されるので、サイズも速度も FP32 と同じです。

対応していない演算もいくつかありましたが、どれも書き換えで回避できました。

| 演算 | 回避策 |
|---|---|
| `nn.LayerNorm` を 2 次元で正規化 | 最後の 2 次元を flatten して 1 次元の LayerNorm |
| `F.max_pool2d(ceil_mode=True)` | 右下をパディングしてから通常の max_pool |
| `torch.fft.rfft` | DFT 行列（cos / sin）との `matmul` |
| `torch.cdist` | `‖a‖² + ‖b‖² − 2ab` を `sqrt` |

## 動的形状の回避策

動的 batch で失敗すると、次のエラーが出ます。

```
TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported
TorchImportException: Model contains unsupported operator(s): _operator.mul
```

どちらも、動的な次元のサイズを使う形状計算（`flatten` や `view(B * S, E)` など）から生まれ、Sentis が受け付けません。
つまり、形状計算が出ない書き方にすれば動きます。

CNN は、`AdaptiveAvgPool2d(1)` + `flatten` を `mean` に置き換えるだけです。

```python
class GlobalMeanPool(torch.nn.Module):
    def forward(self, x):
        return x.mean(dim=(2, 3))

model = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
model.avgpool = GlobalMeanPool()
```

MobileNetV3 は SE ブロックの中のプールも、`keepdim=True` にした同じ置き換えが必要です。

Transformer は、3 次元入力の `nn.Linear` を kernel 1 の `conv1d` に、`nn.MultiheadAttention` を head ごとの `bmm` に置き換えました。
LSTM は、時刻ごとの計算を 2 次元の `nn.Linear` で自分で書きました。どちらも重みはそのまま移せます。
コードはリポジトリの `python/pytorch/export.py` にあります。

これで 5 モデルすべての動的 batch が動き、数値も元のモデルと一致しました（誤差 1.4e-5 以下）。
速度は、LSTM は 5.2 → 3.5 ms と速くなりましたが、Transformer は 1.37 → 1.67 ms と 2 割ほど遅くなりました。

## 結果: 精度と速度

| model | 誤差 `.pt2` / `.onnx` | 推論時間 `.pt2` / `.onnx` | レイヤー数 `.pt2` / `.onnx` |
|---|---|---|---|
| linear_relu | 1.2e-7 / 1.2e-7 | 0.026 / 0.019 ms | 3 / 1 |
| mlp | 3.7e-8 / 4.5e-8 | 0.099 / 0.067 ms | 8 / 3 |
| cnn | 1.9e-8 / 6.0e-8 | 0.30 / 0.29 ms | 9 / 8 |
| lstm | 1.3e-8 / 1.5e-8 | 5.2 / 0.72 ms | 765 / 10 |
| transformer | 5.2e-8 / 1.0e-7 | 1.4 / 0.86 ms | 123 / 72 |
| resnet18 | 4.8e-6 / 4.8e-6 | 22.4 / 24.1 ms | 46 / 40 |
| mobilenet_v3_small | 1.1e-5 / 7.6e-6 | 9.7 / 5.5 ms | 201 / 108 |

誤差は PyTorch との最大絶対誤差です。`.pt2` は ONNX と同じ水準で一致しました。
実画像 100 枚（Imagenette）でも、ResNet18 / MobileNetV3 の `.pt2` は全画像で PyTorch と同じクラスを返しました。

速度は、ResNet18 や CNN は ONNX とほぼ同じですが、LSTM と MobileNetV3 は遅くなりました。
`.pt2` は Core ATen に分解された形のまま Sentis のレイヤーになるので、LSTM は時間方向に展開されて 765 レイヤーになります。
ONNX なら `LSTM` レイヤーにまとまるので、この差がそのまま速度の差になっています。

なお、インポートも ONNX より遅く、ResNet18 で 7.4 s 対 1.2 s でした（Editor で 1 回だけの処理です）。

## 参考

* [What's new in Sentis 2.6](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/whats-new.html)
* [Export and convert a file to PyTorch（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/export-convert-torch.html)
* [Supported PyTorch operators（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/supported-torch-export-operators.html)
* [torch.export](https://docs.pytorch.org/docs/stable/export.html)
* [Imagenette（fast.ai）](https://github.com/fastai/imagenette)
* [検証リポジトリ](https://github.com/ayutaz/unity-ai-inference-benchmark)
