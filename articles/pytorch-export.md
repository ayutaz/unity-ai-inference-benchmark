# Unity Sentis 2.6でONNXを使わずPyTorchモデル（.pt2）を直接動かす

## 初めに

Unity の推論エンジン Sentis（パッケージ名 `com.unity.ai.inference`）は、2.5 から PyTorch の `torch.export` で書き出した
`.pt2` ファイルを直接インポートできるようになりました。これまでは PyTorch → ONNX → Unity という経路が定番でしたが、
ONNX エクスポートを挟まずに Unity へ持ち込めます（2.2〜2.3 では「Inference Engine」という名前でしたが、2.4 で Sentis に戻っています）。

今回は Unity 6.7 + Sentis 2.6.1 で、`.pt2` の直接インポートがどこまで使えるかを試します。
同じモデル・同じ重み・同じ入力の ONNX と並べて、インポートできるか、数値が合うか、速さを比べました。

検証に使ったコードはすべて GitHub に置いています。

- https://github.com/ayutaz/unity-ai-inference-benchmark

結果の要点は次のとおりです。

- 静的形状の `.pt2` は問題なく動きます。7 モデル（Linear+ReLU / MLP / CNN / LSTM / Transformer / ResNet18 / MobileNetV3）すべてで
  インポートと CPU 推論ができ、PyTorch との最大絶対誤差は 1e-8〜1e-5 でした。実画像 100 枚でも全画像で PyTorch と同じクラスを返しました。
- 動的形状の `.pt2` は、そのままではほぼ失敗します。モデルの書き方を変える回避策で、CNN / ResNet18 / MobileNetV3 / LSTM / Transformer が動くようになりました。
- 速度は ONNX と同じか遅いです。LSTM は時間方向に展開されて 765 レイヤーになり、ONNX の約 7 倍遅くなりました。
- FP16 / BF16 の `.pt2` は、インポート時に float32 に戻されます。軽くも速くもなりません。

なお、GPU（GPUCompute）は検証時に VRAM が空いておらず、実 GPU で動かせなかったため測っていません。CPU の結果だけです。

## 開発環境

| 項目 | 環境 |
|---|---|
| OS | Windows 11 |
| Unity | 6000.7.0f1（Unity 6.7） |
| Sentis | `com.unity.ai.inference` 2.6.1 |
| Python | 3.14（uv） |
| PyTorch | 2.9.1+cpu（Sentis 2.6.1 の対応バージョン） |
| torchvision | 0.24.1 |
| ONNX / ONNX Runtime | 1.23.2 / 1.32.0（比較用） |
| CPU | Ryzen 9 5900X |

Sentis 2.6.1 のインポーター（`TorchModelConverter`）には、対応する torch のバージョンとして `2.9.1` が書かれています。
異なるバージョンで作った `.pt2` は警告が出ます（エラーにはなりません）。今回はこれに合わせて 2.9.1 を使っています。

## `.pt2` の書き出しと Unity での読み込み

### ONNX 経由との違い

| 観点 | `.pt2`（torch.export） | `.onnx` |
|---|---|---|
| 書き出し | `torch.export.export` → Core ATen に分解 → `torch.export.save` | `torch.onnx.export` |
| Sentis が受け付ける演算 | Core ATen の約 180 演算 | ONNX opset 7〜25 |
| 動的次元の固定 | インポート設定に無い | インポート設定で固定値に上書きできる |

`.pt2` は ZIP で、Sentis は中の `models/model.json`（グラフ）と `data/weights/`（重み）を読んで変換しています
（同梱ソースの `Editor/Torch/TorchModelConverter.cs`）。変換はインポート時に 1 回だけで、実行時は ONNX から来たモデルと同じ扱いです。

### PyTorch 側

公式ドキュメント（Export and convert a file to PyTorch）の手順どおり、次の 4 段階で書き出します。

1. `torch.export.export` でグラフを取得
2. `run_decompositions` で Core ATen へ分解
3. Python の int 引数を int32 の範囲に丸める
4. `torch.export.save` で保存

```python
import torch

INT32_MIN, INT32_MAX = torch.iinfo(torch.int32).min, torch.iinfo(torch.int32).max

def clamp(a):
    return max(INT32_MIN, min(INT32_MAX, a)) if isinstance(a, int) and not isinstance(a, bool) else a

def export_pt2(model, example_inputs, path, dynamic_shapes=None):
    ep = torch.export.export(model.eval(), example_inputs, dynamic_shapes=dynamic_shapes)
    ep = ep.run_decompositions(torch.export.default_decompositions())
    for node in ep.graph_module.graph.nodes:
        node.args = tuple(clamp(a) for a in node.args)
    ep.graph_module.recompile()
    torch.export.save(ep, path)
```

バッチを動的にする場合は `torch.export.Dim` を使います。

```python
batch = torch.export.Dim("batch", min=1, max=16)
export_pt2(model, (x,), "model_dynamic.pt2", dynamic_shapes={"x": {0: batch}})
```

### Unity 側

`.pt2` をプロジェクトに置くと `ModelAsset` としてインポートされます。推論のコードは ONNX のときと同じです。

```csharp
using Unity.InferenceEngine;
using UnityEngine;

public class MinimalInference : MonoBehaviour
{
    public ModelAsset modelAsset;   // .pt2 / .tflite / .onnx のどれでもよい
    public BackendType backend = BackendType.CPU;

    void Start()
    {
        var model = ModelLoader.Load(modelAsset);
        var shape = model.inputs[0].shape.ToTensorShape();
        using var input = new Tensor<float>(shape);
        using var worker = new Worker(model, backend);

        worker.Schedule(input);
        var output = worker.PeekOutput() as Tensor<float>;
        var values = output.DownloadToArray();
        Debug.Log($"output {output.shape}, first = {values[0]}");
    }
}
```

### 検証方法

| 項目 | 内容 |
|---|---|
| モデル | Linear+ReLU、MLP、CNN（BN 付き）、LSTM（2 層）、Transformer Encoder（2 層）、ResNet18 / MobileNetV3-Small（torchvision 学習済み） |
| 比較するもの | `.pt2`（FP32 静的 / 動的 / FP16 / BF16）と、同じ重みの ONNX（`torch.onnx.export(dynamo=True)`） |
| 誤差 | 乱数入力での PyTorch との最大絶対誤差。分類モデルは実画像 100 枚での Top-1 も確認 |
| 速度 | CPU バックエンド、batch 1。`Schedule()` から出力の `DownloadToArray()` までの p50（Warmup 20 回、100 回 × 5 試行） |
| 実行環境 | Unity Editor と Windows の Standalone Player（IL2CPP、Release ビルド） |

## 結果: インポートできるか

✅ = インポートと CPU 推論に成功、❌ import = インポート失敗、- = 対象外。

| model | FP32 静的 | FP32 動的 batch | 動的 batch（回避策） | FP16 | BF16 | ONNX |
|---|---|---|---|---|---|---|
| linear_relu | ✅ | ✅ | - | ✅ | ✅ | ✅ |
| mlp | ✅ | ✅ | - | ✅ | ✅ | ✅ |
| cnn | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ |
| lstm | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ |
| transformer | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ |
| resnet18 | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ |
| mobilenet_v3_small | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ |

静的形状ならすべて動きました。動的 batch で失敗するものは、次の節の回避策で動くようになります。
系列長を動的にした場合は、Transformer は回避策で動きましたが、LSTM は `torch.export` の段階で失敗しました
（時刻のループが展開されて系列長が定数になるため。ONNX でも同じでした）。

FP16 / BF16 の `.pt2` もインポートできますが、重みは float32 に戻されます。インポート後のサイズは FP32 と同じ（ResNet18 で 44.6MB）で、
推論時間も変わりませんでした。

### 対応していない演算

Sentis のドキュメントとソースで「未対応」「制限あり」とされている演算を、最小のモデルで確かめました。

| 演算 | エラー | 回避策 | 回避策の誤差 |
|---|---|---|---|
| `nn.LayerNorm([8,16])`（2 次元で正規化） | `Rank greater than 1 is not supported` | 最後の 2 次元を flatten して 1 次元の LayerNorm | 6e-7 |
| `nn.LayerNorm(64, elementwise_affine=False)` | `"weight" must be provided` | `elementwise_affine=True`（weight=1, bias=0） | 5e-7 |
| `F.max_pool2d(ceil_mode=True)` | `strides must have same number of values as spatial dimensions` | 右下を -1e9 でパディングしてから通常の max_pool | 完全一致 |
| `F.adaptive_avg_pool2d(7x7 → 3x3)` | `Expecting inputSize 7 to be divisible by outputSize 3` | 窓ごとに `mean` して `stack` | 1e-7 |
| `torch.fft.rfft` | `unsupported operator(s): torch.ops.aten._fft_r2c.default` | DFT 行列（cos / sin）との `matmul` | 1.9e-6 |
| `nn.EmbeddingBag(mode="mean")` | `unsupported operator(s): torch.ops.aten._embedding_bag.default` | `nn.Embedding` + `mean` | 6e-8 |
| `torch.cdist` | `unsupported operator(s): torch.ops.aten._cdist_forward.default` | `‖a‖² + ‖b‖² − 2ab` を `sqrt` | 9.5e-7 |

`nn.GroupNorm`、`F.scaled_dot_product_attention`、forward 内のバッファ書き換えはそのまま動きました。
`_fft_r2c` などの未対応演算は、Sentis の対応演算一覧と `.pt2` のグラフを比べれば Unity に入れる前に分かります。
一方、LayerNorm や pooling の引数の制限は、インポートして初めてエラーになります。

## 動的形状の回避策

### 失敗する理由

動的 batch で失敗したときのエラーは 2 種類でした。

```
TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported
TorchImportException: Model contains unsupported operator(s): _operator.mul
```

どちらも、動的な次元のサイズを使う形状計算から生まれます。

- `sym_size.int`: 動的な次元のサイズを取り出すノードです。`.pt2` では出力に名前が付きますが、Sentis はそれを受け付けません。
- `_operator.mul`: `batch × 系列長` のようなサイズの掛け算が、Python の `operator.mul` としてグラフに残ったものです。
  Sentis が受け付けるのは `torch.ops.aten.*` だけなので、未対応になります。

グラフを調べると、次の処理がこれらを生んでいました。

| 処理 | Core ATen での形 |
|---|---|
| `torch.flatten(x, 1)`（CNN の分類ヘッド） | `view(sym_size(x, 0), -1)` |
| 3 次元入力の `nn.Linear`（Transformer の全結合層） | `view(B * S, E)` → `mm` → `view(B, S, D)` |
| `nn.MultiheadAttention` の head 分割 | `view(S, B * H, D)` |
| `nn.LSTM`（初期状態の作成、出力の `stack`） | `zeros(B, H)`、`cat` → `view(B, S, H)` |

つまり、形状計算が出てこない書き方にすれば動きます。

### CNN: グローバルプールを `mean` に置き換える

`AdaptiveAvgPool2d(1)` + `torch.flatten(x, 1)` の代わりに `x.mean(dim=(2, 3))` を使うと、`sym_size` も `view` も出なくなります。
torchvision のモデルでもモジュールを差し替えるだけです。

```python
class GlobalMeanPool(torch.nn.Module):
    def __init__(self, keepdim):
        super().__init__()
        self.keepdim = keepdim

    def forward(self, x):
        return x.mean(dim=(2, 3), keepdim=self.keepdim)

model = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
model.avgpool = GlobalMeanPool(keepdim=False)   # 後ろの flatten(x, 1) は 2 次元テンソルに対しては何もしない
```

MobileNetV3 は SE ブロックの中にも `AdaptiveAvgPool2d(1)` があるので、そちらは `keepdim=True` で置き換えます。

### Transformer: `view` を使わずに書く

Transformer では、全結合層と head 分割の両方が `view` を使います。そこで次の 2 つに置き換えます。

- 3 次元入力の `nn.Linear` → kernel サイズ 1 の `conv1d`
- `nn.MultiheadAttention` → head ごとに別の射影を持ち、`bmm` で注意を計算して `cat` で結合する

```python
import math

import torch


class TokenLinear(torch.nn.Module):
    """(B, S, E) の最後の次元への nn.Linear を、kernel 1 の conv1d で書いたもの"""
    def __init__(self, weight, bias):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.detach().clone().unsqueeze(-1))  # (out, in, 1)
        self.bias = torch.nn.Parameter(bias.detach().clone())

    def forward(self, x):
        return torch.nn.functional.conv1d(x.transpose(1, 2), self.weight, self.bias).transpose(1, 2)


class HeadwiseSelfAttention(torch.nn.Module):
    """nn.MultiheadAttention(batch_first=True) と同じ計算を、batch / 系列の reshape なしで行う"""
    batch_first = False  # TransformerEncoderLayer の高速パスを通らないようにする

    def __init__(self, mha):
        super().__init__()
        e, h = mha.embed_dim, mha.num_heads
        d = e // h
        self.scale = 1.0 / math.sqrt(d)
        w, b = mha.in_proj_weight, mha.in_proj_bias
        heads = lambda off: torch.nn.ModuleList(
            TokenLinear(w[off + i * d : off + (i + 1) * d], b[off + i * d : off + (i + 1) * d]) for i in range(h))
        self.q, self.k, self.v = heads(0), heads(e), heads(2 * e)
        self.out = TokenLinear(mha.out_proj.weight, mha.out_proj.bias)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None, **_):
        out = [torch.softmax(torch.bmm(q(query), k(key).transpose(1, 2)) * self.scale, dim=-1).bmm(v(value))
               for q, k, v in zip(self.q, self.k, self.v)]
        return self.out(torch.cat(out, dim=-1)), None


for layer in model.encoder.layers:  # nn.TransformerEncoderLayer(batch_first=True)
    layer.self_attn = HeadwiseSelfAttention(layer.self_attn)
    layer.linear1 = TokenLinear(layer.linear1.weight, layer.linear1.bias)
    layer.linear2 = TokenLinear(layer.linear2.weight, layer.linear2.bias)
```

重みはそのまま移すので、学習済みモデルにも使えます（マスクを使うモデルには、この形では使えません）。

### LSTM: 時刻ごとの計算を自分で書く

各時刻のゲート計算を 2 次元の `nn.Linear` だけで書きます。初期状態は 0 なので、`zeros(B, H)` を作らずに最初の時刻だけ再帰項を省きます。
出力は `stack` ではなく `unsqueeze` + `cat` で結合します（`stack` は `cat` + `view` に分解されるため）。
コードはリポジトリの `python/pytorch/export.py`（`UnrolledLSTM`）にあります。

### 回避策の結果

| model / 動的にした次元 | 誤差（PyTorch との最大絶対誤差） | CPU p50 Player（静的 → 回避策） |
|---|---|---|
| resnet18 / batch | batch=1: 3.8e-6、batch=4: 6.7e-6 | - |
| mobilenet_v3_small / batch | batch=1: 1.4e-5、batch=4: 1.3e-5 | - |
| transformer / batch | batch=1: 5.2e-8、batch=4: 1.5e-7 | 1.37 → 1.67 ms |
| transformer / 系列長 | 系列長 16: 5.2e-8、32: 5.2e-8 | 1.37 → 1.72 ms |
| lstm / batch | batch=1: 1.5e-8、batch=4: 1.9e-8 | 5.2 → 3.5 ms |

どれも元のモデルと数値が一致しました。速度はモデルで分かれ、LSTM はレイヤー数が減って（765 → 670）速くなりましたが、
Transformer は 2 割ほど遅くなりました。動的形状が必要なときだけ使うのがよさそうです。

`torch.export` の後に `ep.graph` を見て `sym_size` と `_operator.*` がなければ、Unity に入れる前に通るかどうか分かります。

## 結果: 精度と速度

### 数値誤差

乱数入力での、PyTorch（FP32）との最大絶対誤差です。

| model | `.pt2` FP32 | `.onnx` FP32 | `.pt2` FP16 | `.pt2` BF16 |
|---|---|---|---|---|
| linear_relu | 1.2e-7 | 1.2e-7 | 1.1e-4 | 1.0e-3 |
| mlp | 3.7e-8 | 4.5e-8 | 8.4e-5 | 5.6e-4 |
| cnn | 1.9e-8 | 6.0e-8 | 6.3e-5 | 6.3e-4 |
| lstm | 1.3e-8 | 1.5e-8 | 5.0e-5 | 3.9e-4 |
| transformer | 5.2e-8 | 1.0e-7 | 8.1e-5 | 1.1e-3 |
| resnet18 | 4.8e-6 | 4.8e-6 | 1.2e-2 | 8.7e-2 |
| mobilenet_v3_small | 1.1e-5 | 7.6e-6 | 6.0e-2 | 5.7e-1 |

FP32 の `.pt2` は ONNX と同じ水準で PyTorch と一致しました。FP16 / BF16 は、重みを丸めた分だけ誤差が増えます。

分類モデルは、実画像（Imagenette の val から 10 クラス × 10 枚 = 100 枚）でも確かめました。

| model | 形式 | Top-1 正解率 | PyTorch と同じクラス |
|---|---|---|---|
| resnet18 | PyTorch | 0.72 | - |
| resnet18 | `.pt2` FP32（静的 / 動的の回避策） | 0.72 | 100/100 |
| resnet18 | `.onnx` FP32 | 0.72 | 100/100 |
| resnet18 | `.pt2` FP16 / BF16 | 0.72 | 100/100 |
| mobilenet_v3_small | PyTorch | 0.70 | - |
| mobilenet_v3_small | `.pt2` FP32（静的 / 動的の回避策） | 0.70 | 100/100 |
| mobilenet_v3_small | `.onnx` FP32 | 0.70 | 100/100 |
| mobilenet_v3_small | `.pt2` FP16 | 0.70 | 100/100 |
| mobilenet_v3_small | `.pt2` BF16 | 0.70 | 96/100 |

FP32 の `.pt2` は、100 枚すべてで PyTorch と同じクラスを返しました。Editor と Player の結果も一致しています。

### 推論時間

CPU バックエンド、batch 1 の p50 です。

| model | `.pt2` Editor | `.onnx` Editor | `.pt2` Player | `.onnx` Player | Sentis レイヤー数（pt2 / onnx） |
|---|---|---|---|---|---|
| linear_relu | 0.087 ms | 0.058 ms | 0.026 ms | 0.019 ms | 3 / 1 |
| mlp | 0.22 ms | 0.17 ms | 0.099 ms | 0.067 ms | 8 / 3 |
| cnn | 0.47 ms | 0.44 ms | 0.30 ms | 0.29 ms | 9 / 8 |
| lstm | 14.4 ms | 2.0 ms | 5.2 ms | 0.72 ms | 765 / 10 |
| transformer | 3.1 ms | 2.2 ms | 1.4 ms | 0.86 ms | 123 / 72 |
| resnet18 | 25.4 ms | 27.8 ms | 22.4 ms | 24.1 ms | 46 / 40 |
| mobilenet_v3_small | 14.0 ms | 10.4 ms | 9.7 ms | 5.5 ms | 201 / 108 |

![PyTorch: Player での CPU 推論時間](../results/figures/latency_pytorch_CPU_player.png)

畳み込みが中心の ResNet18 や CNN は ONNX とほぼ同じです。差が大きいのは、Core ATen への分解でグラフの形が変わるモデルでした。

- LSTM: ONNX では Sentis の `LSTM` レイヤーになりますが、`.pt2` は時間方向（20 ステップ）に展開され、`Add` 121、`Mul` 120、`Sigmoid` 120… と 765 レイヤーになりました。
- MLP / Transformer: ONNX では `Dense` にまとまる全結合層が、`.pt2` では `MatMul` + `Add` のままです。

Sentis は Core ATen の演算を 1 つずつレイヤーに置き換えるので、PyTorch 側で分解された形がそのまま実行時のコストになります。

また、Player は Editor より速く、小さいモデルでは半分以下の時間になりました。実機での速さを見積もるなら Player で測った方がよいです。

インポート時間は ONNX より長く、ResNet18 で 7.4 s 対 1.2 s（約 6 倍）でした。ただ、インポートは Editor で 1 回だけの処理なので、実行時には関係しません。

## まとめ

`.pt2` の直接インポートは、静的形状のモデルなら ONNX と同じ精度で動きました。ONNX エクスポートを挟まずに PyTorch のまま持ち込めるのは便利です。
一方で、動的形状はモデルの書き方次第で、速度も ONNX と同じか遅くなります。現時点では次の使い分けがよさそうです。

- 静的形状のモデル → `.pt2` でそのまま使える
- 動的 batch / 系列長が必要 → `sym_size` と `_operator.*` がグラフに出ない書き方に置き換える。難しければ ONNX
- LSTM / GRU など、ONNX で専用の演算になるモデル → ONNX の方が速い

モデルを軽くするために Sentis 側で重みを量子化する方法（Float16 / Uint8）は、別の記事にまとめました。

## 参考

* [Sentis ドキュメント](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/index.html)
* [Export and convert a file to PyTorch（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/export-convert-torch.html)
* [Supported PyTorch operators（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/supported-torch-export-operators.html)
* [torch.export](https://docs.pytorch.org/docs/stable/export.html)
* [Core ATen IR](https://docs.pytorch.org/docs/stable/torch.compiler_ir.html)
* [Imagenette（fast.ai）](https://github.com/fastai/imagenette)
* [検証リポジトリ](https://github.com/ayutaz/unity-ai-inference-benchmark)
