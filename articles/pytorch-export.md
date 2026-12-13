# UnityでONNXを使わずPyTorchモデルを直接動かす【Sentis 2.6】

## 初めに

Unity の推論エンジン Sentis（パッケージ名 `com.unity.ai.inference`）は、2.5 から PyTorch の `torch.export` で書き出した
`.pt2` ファイルを直接インポートできるようになりました。これまでは PyTorch → ONNX → Unity という経路が定番でしたが、
ONNX エクスポートを挟まずに Unity へ持ち込めます。

本記事では Unity 6.7 + Sentis 2.6.1 で、`.pt2` の直接インポートがどこまで実用になるかを検証します。
同じモデル・同じ重み・同じ入力の ONNX と並べて、インポートの成否、数値誤差、推論時間、メモリを比べました。

検証に使ったコードはすべて GitHub に置いています。

- https://github.com/ayutaz/unity-ai-inference-benchmark

今回の結果の要点は次のとおりです。

- 静的形状の `.pt2` は実用レベルで動きます。7 モデル（Linear+ReLU / MLP / CNN / LSTM / Transformer / ResNet18 / MobileNetV3）すべてが
  インポート・CPU 推論でき、PyTorch（FP32 eager）との最大絶対誤差は 1e-8〜1e-5 でした。
- 動的形状の `.pt2` は、そのままではほぼ失敗します。形状計算で生まれる `sym_size.int` と `_operator.mul` を Sentis が受け付けません。
  形状計算が出ない書き方にモデルを置き換える回避策で、CNN / ResNet18 / MobileNetV3 / LSTM / Transformer の動的 batch と、
  Transformer の動的系列長が動くようになりました（数値は PyTorch と一致。速度はモデルによって速くも遅くもなる）。
- 速度は ONNX と同じか遅いです。Core ATen への分解がそのまま Sentis のレイヤーになるため、LSTM は時間方向に展開され
  （765 レイヤー）、同じ重みの ONNX（10 レイヤー）より約 7 倍遅くなりました。インポートも ONNX より遅く、ResNet18 で約 6 倍かかりました。
- FP16 / BF16 の `.pt2` はインポート時に float32 に戻されます。サイズも速度も FP32 と同じで、誤差だけが増えます。
- 実画像 100 枚（Imagenette）では、FP32 の `.pt2` は動的形状の回避策を入れたものも含めて、全画像で PyTorch と同じクラスを返しました。
  一方、読み込み後に Sentis の Uint8 で重みを量子化すると、MobileNetV3 の正解率が 0.70 から 0.01 に落ちました。
  BN を畳み込んだ最初の Conv を、テンソル全体で 1 つのスケールで量子化していることが原因です。
- GPU（GPUCompute）は、検証時に GPU の VRAM が枯渇していて Unity が実 GPU を使えなかったため未計測です（後述）。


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
| GPU | RTX 4070 Ti SUPER 16GB |

注意: Sentis 2.6.1 のインポーター（`TorchModelConverter`）には対応する torch のバージョンとして `2.9.1` が書かれています。
異なるバージョンで作った `.pt2` は警告が出ます（エラーにはなりません）。本記事ではこれに合わせて 2.9.1 を使っています。

## ONNX 経由との違い

| 観点 | `.pt2`（torch.export） | `.onnx` |
|---|---|---|
| 書き出し | `torch.export.export` → Core ATen に分解 → `torch.export.save` | `torch.onnx.export` |
| Sentis が受け付ける演算 | Core ATen の約 180 演算（`supported-torch-export-operators`） | ONNX opset 7〜25 |
| 動的次元の固定 | インポート設定に無い | インポート設定で固定値に上書きできる |
| 中間フォーマット | 不要 | ONNX エクスポーターの対応状況に依存 |

`.pt2` の読み込み処理は、同梱ソースの `Editor/Torch/TorchModelConverter.cs` にあります。
`.pt2` は ZIP で、中の `models/model.json`（グラフ）と `data/weights/`（重み）を読んで Sentis のモデルに変換しています。
変換はインポート時に 1 回だけ行われ、実行時は ONNX から来たモデルと同じ `Model` になります。

## PyTorch 側: `.pt2` の書き出し

公式ドキュメント（`export-convert-torch.md`）の手順どおり、次の 4 段階で書き出します。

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

uv での環境構築は次のとおりです（CPU 版の torch を使う設定は `pyproject.toml` を参照してください）。

```bash
uv sync
uv run python -m pytorch.generate
```

## Unity 側: 推論コード

`.pt2` をプロジェクトに置くと `ModelAsset` としてインポートされます。推論のコードは ONNX のときと同じです。

```csharp
using Unity.InferenceEngine;
using UnityEngine;

public class MinimalInference : MonoBehaviour
{
    public ModelAsset modelAsset;   // .pt2 / .tflite / .onnx のどれでもよい
    public BackendType backend = BackendType.GPUCompute;

    void Start()
    {
        var model = ModelLoader.Load(modelAsset);
        var shape = model.inputs[0].shape.ToTensorShape();
        using var input = new Tensor<float>(shape);
        using var worker = new Worker(model, backend);

        worker.Schedule(input);
        var output = worker.PeekOutput() as Tensor<float>;
        var values = output.DownloadToArray();   // GPU の計算完了まで待つ
        Debug.Log($"output {output.shape}, first = {values[0]}");
    }
}
```

（リポジトリの `UnityProject/Assets/Benchmark/Samples/MinimalInference.cs`）

## 検証方法

| 測定条件 | 内容 |
|---|---|
| モデル | Linear+ReLU、MLP、CNN（BN 付き）、LSTM（2 層）、Transformer Encoder（2 層）、ResNet18 / MobileNetV3-Small（torchvision 学習済み） |
| バリアント | `fp32_static`、`fp32_dynamic`（batch 1〜16）、`fp32_dynamic_seq`（系列長）、`fp16`、`bf16`、同じ重みの `onnx_fp32`（`torch.onnx.export(dynamo=True)`） |
| 入力 | seed 42 の乱数（同じ `.npy` を PyTorch / ONNX Runtime / Unity で共有） |
| 計測 | Unity Editor、CPU バックエンド。Warmup 20 回、100 回 × 独立試行 5 回（試行ごとに Worker を作り直す） |
| 推論時間 | 入力を設定済みの Worker で `Schedule()` → 全出力を `DownloadToArray()` するまでの p50 |
| 誤差 | PyTorch（FP32 eager）の出力との最大絶対誤差。分類モデルは実画像 100 枚での Top-1 も見る（結果9） |

Unity 側はすべて CLI（`-batchmode -executeMethod`）で実行し、結果を JSON に書き出しています。手順はリポジトリの README にあります。

## 結果1: インポートできるか

✅ = インポートと CPU 推論に成功、❌ import = インポート失敗、❌ export = `torch.export` 自体が失敗、- = 対象外。

| model | fp32_static | fp32_dynamic | fp32_dynamic_nosym（回避策） | fp16 | bf16 | onnx_fp32 | onnx_fp32_dynamic |
|---|---|---|---|---|---|---|---|
| linear_relu | ✅ | ✅ | - | ✅ | ✅ | ✅ | ✅ |
| mlp | ✅ | ✅ | - | ✅ | ✅ | ✅ | ✅ |
| cnn | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ | ✅ |
| lstm | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ | ✅ |
| transformer | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ | ✅ |
| resnet18 | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ | ✅ |
| mobilenet_v3_small | ✅ | ❌ import | ✅ | ✅ | ✅ | ✅ | ✅ |

系列長を動的にした場合は、次のとおりでした。

| model | fp32_dynamic_seq | fp32_dynamic_seq_nosym（回避策） | onnx_fp32_dynamic_seq |
|---|---|---|---|
| lstm | ❌ export | ❌ export | ❌ export |
| transformer | ❌ import | ✅ | ✅ |

LSTM は、時刻のループが展開されて系列長が定数に特殊化されるため、`torch.export` の段階で失敗します（回避策でも同じです）。

### 動的 batch が失敗する理由

失敗したときのエラーは 2 種類でした。

```
TorchLayerImportException: torch.ops.aten.sym_size.int: Named symbolic ints are not supported
TorchImportException: Model contains unsupported operator(s): _operator.mul
```

どちらも、動的な次元のサイズを使う形状計算から生まれます。

- `sym_size.int`: 動的な次元のサイズを取り出すノードです。`.pt2` の `model.json` では、その出力が
  `{"as_sym_int": {"as_name": "sym_size_int_1"}}` と名前付きで書かれますが、Sentis の `TorchModelConverter.SetOutputSymInt` は
  `as_name` を受け付けません。
- `_operator.mul`: `batch × 系列長` のようなサイズの掛け算が、Python の `operator.mul` としてグラフに残ったものです。
  Sentis の対応演算は `torch.ops.aten.*` だけなので、未対応として拒否されます。

グラフを調べると、次の処理がこれらを生んでいました。

| 処理 | Core ATen での形 |
|---|---|
| `torch.flatten(x, 1)`（CNN の分類ヘッド） | `view(sym_size(x, 0), -1)` |
| 3 次元入力の `nn.Linear`（Transformer の各全結合層） | `view(B * S, E)` → `mm` → `view(B, S, D)` |
| `nn.MultiheadAttention` の head 分割 | `view(S, B * H, D)` |
| `nn.LSTM`（初期状態の作成、出力の `stack`） | `zeros(B, H)`、`cat` → `view(B, S, H)` |

形状計算が出てこない Linear / MLP の動的 batch は、batch=4 の入力でも PyTorch と一致しました（最大絶対誤差 1e-7 以下）。

### 回避策: グローバルプールを `mean` に置き換える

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

MobileNetV3 は SE ブロックの中にも `AdaptiveAvgPool2d(1)`（属性名も `avgpool`）があるので、そちらは `keepdim=True` に置き換えます。
これで CNN / ResNet18 / MobileNetV3 の動的 batch がインポートでき、batch=1 と batch=4 のどちらも PyTorch と一致しました
（最大絶対誤差 ResNet18: 3.8e-6 / 6.7e-6、MobileNetV3: 1.4e-5 / 1.3e-5）。

### 回避策: Transformer は `view` を使わずに書く

Transformer では、全結合層と head 分割の両方が `view` を使います。そこで、次の 2 つに置き換えます。

- 3 次元入力の `nn.Linear` → kernel サイズ 1 の `conv1d`（`aten.convolution` は `view` を使わない）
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
    batch_first = False  # TransformerEncoderLayer の高速パス（MultiheadAttention 前提）を通らないようにする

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

### 回避策: LSTM は時刻ごとの計算を自分で書く

LSTM は、各時刻のゲート計算を 2 次元の `nn.Linear`（`addmm`）だけで書きます。初期状態は 0 なので、`zeros(B, H)` を作らずに
最初の時刻だけ再帰項を省きます。出力は `stack` ではなく `unsqueeze` + `cat` で結合します（`stack` は `cat` + `view` に分解されるため）。
コードはリポジトリの `python/pytorch/export.py`（`UnrolledLSTM`）にあります。

### 回避策の結果

| model / 動的にした次元 | Sentis のレイヤー数（元 → 回避策） | CPU p50 Editor（静的 → 回避策） | CPU p50 Player（静的 → 回避策） | PyTorch との最大絶対誤差 |
|---|---|---|---|---|
| transformer / batch | 123 → 111 | 3.1 → 3.0 ms | 1.37 → 1.67 ms | batch=1: 5.2e-8、batch=4: 1.5e-7 |
| transformer / 系列長 | 123 → 111 | 3.1 → 3.1 ms | 1.37 → 1.72 ms | 系列長 16: 5.2e-8、32: 5.2e-8 |
| lstm / batch | 765 → 670 | 14.4 → 11.3 ms | 5.2 → 3.5 ms | batch=1: 1.5e-8、batch=4: 1.9e-8 |

どれも PyTorch の元のモデルと一致しました（誤差は Editor と Player で同じ）。速度への影響はモデルで分かれます。

- LSTM: レイヤー数が減った分、Editor でも Player でも静的形状より速くなりました。それでも ONNX（`LSTM` レイヤー、Player で 0.72 ms）には及びません。
  一方、変換後のサイズは 0.77MB から 1.21MB に増えました。
- Transformer: Editor ではほぼ同じでしたが、Player では 2 割ほど遅くなりました。head ごとに分けた射影と `bmm` が、まとめて計算する元の形より
  小さな演算の数を増やしているためと考えられます。動的形状が必要なときだけ使うのがよさそうです。

## 結果2: 数値誤差

CPU バックエンドでの、PyTorch（FP32 eager）との最大絶対誤差です。

| model | `.pt2` fp32 | `.onnx` fp32 | `.pt2` fp16 | `.pt2` bf16 |
|---|---|---|---|---|
| linear_relu | 1.2e-7 | 1.2e-7 | 1.1e-4 | 1.0e-3 |
| mlp | 3.7e-8 | 4.5e-8 | 8.4e-5 | 5.6e-4 |
| cnn | 1.9e-8 | 6.0e-8 | 6.3e-5 | 6.3e-4 |
| lstm | 1.3e-8 | 1.5e-8 | 5.0e-5 | 3.9e-4 |
| transformer | 5.2e-8 | 1.0e-7 | 8.1e-5 | 1.1e-3 |
| resnet18 | 4.8e-6 | 4.8e-6 | 1.2e-2 | 8.7e-2 |
| mobilenet_v3_small | 1.1e-5 | 7.6e-6 | 6.0e-2 | 5.7e-1 |

FP32 の `.pt2` は ONNX と同じ水準で PyTorch と一致しました。FP16 / BF16 の `.pt2` は、PyTorch で `model.half()` /
`model.bfloat16()` にした時点で丸められた重みが float32 として取り込まれます。そのため誤差は FP16 / BF16 の丸め分だけ増えます。
インポート後のモデルサイズは FP32 と同じ（ResNet18 で 44.6MB）で、推論時間も変わりませんでした。

![PyTorch: 最大絶対誤差](../results/figures/error_pytorch_editor.png)

## 結果3: 推論時間（CPU）

Unity Editor、CPU バックエンド、batch=1 の p50 です。

| model | `.pt2` fp32 | `.onnx` fp32 | Sentis レイヤー数（pt2 / onnx） |
|---|---|---|---|
| linear_relu | 0.087 ms | 0.058 ms | 3 / 1 |
| mlp | 0.22 ms | 0.17 ms | 8 / 3 |
| cnn | 0.47 ms | 0.44 ms | 9 / 8 |
| lstm | 14.4 ms | 2.0 ms | 765 / 10 |
| transformer | 3.1 ms | 2.2 ms | 123 / 72 |
| resnet18 | 25.4 ms | 27.9 ms | 46 / 40 |
| mobilenet_v3_small | 14.0 ms | 10.4 ms | 201 / 108 |

![PyTorch: CPU 推論時間](../results/figures/latency_pytorch_CPU_editor.png)

畳み込みが中心の ResNet18 や CNN は ONNX とほぼ同じです。差が大きいのは、グラフの形が変わるモデルでした。

- LSTM: ONNX では Sentis の `LSTM` レイヤー 2 個になりますが、`.pt2` は Core ATen に分解された時点で
  時間方向（20 ステップ）に展開され、`Add` 121、`Mul` 120、`Sigmoid` 120… と 765 レイヤーになりました。
- MLP / Transformer: ONNX では `Dense` にまとまる全結合層が、`.pt2` では `MatMul` + `Add` のままです。
- MobileNetV3: `.pt2` は 201 レイヤー、ONNX は 108 レイヤーでした。

Sentis のインポーターは Core ATen の演算を 1 つずつレイヤーに置き換えるため、PyTorch 側で分解された形がそのまま実行時のコストになります。

## 結果4: インポート時間とモデルサイズ

`AssetDatabase.ImportAsset` を強制再インポートで 5 回測った p50 です。

| model | `.pt2` | `.onnx` | Sentis 変換後サイズ |
|---|---|---|---|
| resnet18 | 7.4 s | 1.2 s | 44.6 MB（どちらも） |
| mobilenet_v3_small | 2.8 s | 0.68 s | 9.7 MB |
| lstm | 0.82 s | 0.10 s | 0.77 MB / 0.06 MB |
| transformer | 0.21 s | 0.15 s | 0.29 MB / 0.27 MB |

インポートは ONNX より遅く、ResNet18 で約 6 倍、LSTM で約 8 倍、Transformer で約 1.4 倍でした。インポートはエディタで 1 回だけ行う処理で、ビルド後の実行時には関係しません。

## 結果5: 対応していない演算と回避策

Sentis のドキュメントとインポーターのソースで「未対応」「制限あり」とされている演算を、最小のモデルで確認しました。

| probe | そのまま | エラー | 回避策 | 回避策の結果 |
|---|---|---|---|---|
| `nn.LayerNorm([8,16])`（2 次元で正規化） | ❌ | `"normalized_shape" is of rank 2. Rank greater than 1 is not supported` | 最後の 2 次元を flatten して 1 次元の LayerNorm | ✅ 6e-7 |
| `nn.LayerNorm(64, elementwise_affine=False)` | ❌ | `"weight" must be provided` | `elementwise_affine=True`（weight=1, bias=0） | ✅ 5e-7 |
| `F.max_pool2d(ceil_mode=True)` | ❌ | `Pool.InputError: strides must have same number of values as spatial dimensions` | 右下を -1e9 でパディングしてから通常の max_pool | ✅ 完全一致 |
| `F.adaptive_avg_pool2d(7x7 → 3x3)` | ❌ | `Expecting inputSize 7 to be divisible by outputSize 3` | 窓ごとに `mean` して `stack` | ✅ 1e-7 |
| `torch.fft.rfft` | ❌ | `unsupported operator(s): torch.ops.aten._fft_r2c.default` / 複素数型 | DFT 行列（cos / sin）との `matmul` | ✅ 1.9e-6 |
| `nn.EmbeddingBag(mode="mean")` | ❌ | `unsupported operator(s): torch.ops.aten._embedding_bag.default` | `nn.Embedding` + `mean` | ✅ 6e-8 |
| `torch.cdist` | ❌ | `unsupported operator(s): torch.ops.aten._cdist_forward.default` | `‖a‖² + ‖b‖² − 2ab` を `sqrt` | ✅ 9.5e-7 |
| `nn.GroupNorm` | ✅ | — | — | 9.5e-7 |
| `F.scaled_dot_product_attention` | ✅ | — | — | 6.6e-7 |
| forward 内のバッファ書き換え | ✅ | — | — | 完全一致 |

右端の値は、PyTorch で元の演算を実行した出力との最大絶対誤差です。`_fft_r2c` / `_embedding_bag` / `_cdist_forward` は、
Sentis の対応演算一覧にないことを Python 側の静的チェックで事前に検出できます。一方、LayerNorm や pooling の引数の制限は
演算名だけでは分からず、インポートして初めてエラーになります。

## 結果6: Sentis 側の量子化

`.pt2` 自体には量子化された重みを入れられない（Sentis は量子化型に未対応）ので、FP32 の `.pt2` を読み込んだ後に
Sentis の `ModelQuantizer.QuantizeWeights` で重みを量子化する方法も試しました。

```csharp
var model = ModelLoader.Load(modelAsset);
ModelQuantizer.QuantizeWeights(QuantizationType.Uint8, ref model);
// 量子化したモデルは一度シリアライズして読み直す（後述）
using var stream = new MemoryStream();
ModelWriter.Save(stream, model);
stream.Position = 0;
model = ModelLoader.Load(stream);
```

| model | FP32 サイズ / 時間 | Float16 サイズ / 時間 / 誤差 | Uint8 サイズ / 時間 / 誤差 |
|---|---|---|---|
| resnet18 | 44.6 MB / 25.4 ms | 22.3 MB / 45.9 ms / 7.5e-3 | 11.2 MB / 41.8 ms / 0.69 |
| mobilenet_v3_small | 9.7 MB / 14.0 ms | 4.9 MB / 20.5 ms / 3.3e-2 | 2.5 MB / 20.2 ms / 5.1（Top-1 不一致） |
| transformer | 0.29 MB / 3.1 ms | 0.16 MB / 3.6 ms / 8.6e-5 | 0.10 MB / 3.8 ms / 1.7e-3 |

サイズはドキュメントどおり 1/2・1/4 になりますが、CPU では実行時に毎回 float32 へ戻す処理が入るので推論は遅くなりました。
Uint8 では MobileNetV3 の出力が大きく崩れました。実画像では正解率が 1% まで落ちます（原因は結果9 で説明します）。

注意: Sentis 2.6.1 では、`QuantizeWeights` した直後の `Model` をそのまま `Worker` に渡すと推論時に例外になりました
（Float16 は `ModelStorage.GetTensor` で `KeyNotFoundException`、Uint8 は `DequantizeUint8.Execute` で `NullReferenceException`）。
公式ドキュメントの手順どおり `ModelWriter.Save` → `ModelLoader.Load` を挟むと正しく動きます。

なお、今回は PyTorch（torch.export の `.module()`）や ONNX Runtime をネイティブで実行したときの推論時間は計測していません。本記事の推論時間はすべて Unity（Sentis）上の値で、比較は Sentis 内での `.pt2` と `.onnx` の比較です。

## 結果7: 初回推論・GC・メモリ

| model | 初回推論 `.pt2` / `.onnx` | p50 | p99 |
|---|---|---|---|
| resnet18 | 35.3 / 27.3 ms | 25.4 / 27.8 ms | 39.4 / 39.1 ms |
| mobilenet_v3_small | 16.6 / 21.1 ms | 14.0 / 10.4 ms | 25.9 / 20.1 ms |
| lstm | 23.2 / 22.5 ms | 14.4 / 2.0 ms | 26.6 / 6.0 ms |
| transformer | 3.7 / 6.4 ms | 3.1 / 2.2 ms | 6.2 / 4.1 ms |

初回推論は、Worker を作った直後の 1 回目の `Schedule()` から出力の取得までです（1 回だけの計測値なので、ばらつきを含みます）。
定常時（p50）より 1〜10 ms 程度長くなりました。

GC Alloc は、どのモデルでも `Schedule()` だけなら 0 バイトでした。`DownloadToArray()` を含めると、出力の配列分だけ確保されます
（ResNet18 の 1000 クラス出力で約 4KB）。毎フレーム推論する場合は、出力を読む回数を減らすか、読み出し先の配列を使い回す設計が向いています。

RAM（プロセスのワーキングセット）の増減も記録しましたが、Editor 上では GC やワーキングセットの縮小と区別がつかず、
マイナスの値も多かったため、本記事では使っていません。

Standalone Player（Release ビルド）では、出力の配列を確保しているはずの `DownloadToArray()` を含めても 0 バイトと記録されました。`ProfilerRecorder` の "GC Allocated In Frame" が Release ビルドでは値を返さないためと考えられるので、Player の GC は未計測として扱っています。

## 結果8: Standalone Player（IL2CPP）での推論時間

ここまでの数値は Unity Editor（Mono）上のものです。同じモデルを Windows の Standalone Player（IL2CPP、Release ビルド）に入れ、
同じ手順で計測しました（CPU バックエンド、batch=1 の p50）。

| model | `.pt2` Editor → Player | `.onnx` Editor → Player |
|---|---|---|
| linear_relu | 0.087 → 0.026 ms | 0.058 → 0.019 ms |
| mlp | 0.22 → 0.099 ms | 0.17 → 0.067 ms |
| cnn | 0.47 → 0.30 ms | 0.44 → 0.29 ms |
| lstm | 14.4 → 5.2 ms | 2.0 → 0.72 ms |
| transformer | 3.1 → 1.4 ms | 2.2 → 0.86 ms |
| resnet18 | 25.4 → 22.4 ms | 27.8 → 24.1 ms |
| mobilenet_v3_small | 14.0 → 9.7 ms | 10.4 → 5.5 ms |

![PyTorch: Player での CPU 推論時間](../results/figures/latency_pytorch_CPU_player.png)

Player は Editor より速く、PyTorch / LiteRT の全 115 件の中央値で約半分の時間になりました。小さいモデルほど差が大きく、
ResNet18 のように畳み込みの計算が大半を占めるモデルでは 1 割ほどの差です。Editor では推論以外の C# 側の処理（Mono）が
重く出ていると考えられるので、実機での性能を見積もるときは Player で計測した方がよいです。

`.pt2` と `.onnx` の関係は Player でも変わりませんでした。LSTM は 5.2 ms 対 0.72 ms（約 7 倍）、MobileNetV3 は 9.7 ms 対 5.5 ms で、
グラフの形の差がそのまま残っています。

出力の誤差は Editor と Player で一致しました。違いが出たのは、Sentis の Uint8 量子化を実行時にかけた 7 件だけです（差は最大 4.1e-5）。

## 結果9: 実画像での Top-1

ここまでの誤差は、乱数入力 1 件での比較でした。分類モデルの予測が実際に変わらないかを見るため、実画像でも確認しました。

| 測定条件 | 内容 |
|---|---|
| 画像 | Imagenette（ImageNet の 10 クラスのサブセット、160 px 版）の val から各クラス 10 枚、計 100 枚（seed 42 で選択） |
| 前処理 | torchvision の重みに付属する transforms（256 にリサイズ → 224 で中央を切り出し → ImageNet の平均・標準偏差で正規化） |
| 実行 | 1 枚ずつ batch 1 で推論（Unity Editor と Player、CPU） |
| 指標 | 正解ラベルとの Top-1 正解率、PyTorch（FP32 eager）との Top-1 一致数、logits の最大絶対誤差 |

100 枚なので正解率は目安です。見たいのは、PyTorch と同じクラスを返すかどうかです。

| model | variant | Top-1 正解率 | PyTorch との一致 | 最大絶対誤差 |
|---|---|---|---|---|
| resnet18 | PyTorch（参照） | 0.72 | - | - |
| resnet18 | fp32_static | 0.72 | 100/100 | 2.5e-5 |
| resnet18 | fp32_dynamic_nosym（回避策） | 0.72 | 100/100 | 2.7e-5 |
| resnet18 | onnx_fp32 | 0.72 | 100/100 | 2.5e-5 |
| resnet18 | fp16 | 0.72 | 100/100 | 2.9e-2 |
| resnet18 | bf16 | 0.72 | 100/100 | 0.24 |
| resnet18 | fp32_static + Sentis Float16 | 0.72 | 100/100 | 1.7e-2 |
| resnet18 | fp32_static + Sentis Uint8 | 0.70 | 95/100 | 1.3 |
| mobilenet_v3_small | PyTorch（参照） | 0.70 | - | - |
| mobilenet_v3_small | fp32_static | 0.70 | 100/100 | 4.2e-5 |
| mobilenet_v3_small | fp32_dynamic_nosym（回避策） | 0.70 | 100/100 | 4.3e-5 |
| mobilenet_v3_small | onnx_fp32 | 0.70 | 100/100 | 5.8e-5 |
| mobilenet_v3_small | fp16 | 0.70 | 100/100 | 0.19 |
| mobilenet_v3_small | bf16 | 0.70 | 96/100 | 2.2 |
| mobilenet_v3_small | fp32_static + Sentis Float16 | 0.70 | 100/100 | 0.28 |
| mobilenet_v3_small | fp32_static + Sentis Uint8 | 0.01 | 1/100 | 24.4 |

Editor と Player の結果は、全項目で一致しました。

FP32 の `.pt2` は、動的形状の回避策を入れたものも含めて、100 枚すべてで PyTorch と同じクラスを返しました。
FP16 / BF16 の `.pt2` も予測はほぼ変わりません（BF16 の MobileNetV3 だけ 4 枚で変わりました）。

崩れたのは、Sentis の Uint8 で量子化した MobileNetV3 です。正解率が 0.70 から 0.01 になりました。
乱数入力では「誤差が大きい」としか分かりませんでしたが、実画像で見るとほぼすべての画像で予測が変わっていました。

### Uint8 で MobileNetV3 が崩れる理由

Sentis 2.6.1 のソース（`QuantizeConstantsPass.cs`）を見ると、Uint8 は Conv / Dense / MatMul / Gather の定数入力（重みと bias）を、
テンソル全体の最小値・最大値から決めた 1 つのスケールで量子化しています（per-tensor の非対称量子化）。
また、インポートしたグラフには BatchNormalization 層がありません。BN は直前の Conv に畳み込まれています。

この 2 つを PyTorch で再現したところ（`python/pytorch/sentis_uint8.py`）、Sentis と同じ結果になりました。

| model | 条件 | Top-1 正解率 | PyTorch との一致 |
|---|---|---|---|
| resnet18 | BN を畳み込み + per-tensor の uint8（Sentis と同じ） | 0.70 | 95/100 |
| mobilenet_v3_small | BN を畳み込み + per-tensor の uint8（Sentis と同じ） | 0.01 | 1/100 |
| mobilenet_v3_small | 最初の Conv（`features.0.0`）だけ per-tensor の uint8 | 0.02 | 1/100 |
| mobilenet_v3_small | 重みを出力チャネルごとのスケールで uint8（per-channel） | 0.64 | 85/100 |

最初の Conv 1 層だけで崩れます。この層は BN を畳み込むと一部の出力チャネルの重みが大きくなり、
チャネルごとの最大絶対値は中央値 0.19 に対して最大 17.5 でした。テンソル全体で 1 つのスケール（1 段あたり約 0.07 以上）にすると、
ほかのチャネルの重みがほとんど 0 に丸められてしまいます。ResNet18 の最初の Conv は中央値 0.058・最大 0.39 と差が小さく、崩れませんでした。

Sentis の Uint8 量子化には per-channel の設定がありません。BN を含む MobileNet 系のモデルでは、Float16 を使うのが無難です。

## GPU（GPUCompute）について

今回の検証時は、別のプロセスが GPU の VRAM をほぼ使い切っていて（16,194 / 16,376 MiB）、D3D11 / D3D12 の
ハードウェアデバイス作成が `0x8007000E`（E_OUTOFMEMORY）で失敗しました。Unity はこの場合 Microsoft Basic Render Driver
（ソフトウェアラスタライザ）で起動するため、GPUCompute の結果は実 GPU の性能になりません。ベンチマークは実 GPU がないことを検出して
GPUCompute を実行せず「未計測」として記録しているので、本記事に GPU の数値はありません。

## `.pt2` と ONNX の使い分け

`.pt2` の直接インポートは、ONNX エクスポートで詰まりがちなモデルを PyTorch のまま持ち込める点が魅力です。
静的形状のモデルなら、数値は PyTorch と 1e-5 以下で一致しました。

一方で、動的形状はグラフの書き方に強く依存します。動的な次元を `view` / `reshape` に渡す処理があると、Sentis 2.6.1 では
インポートできません。ただし、形状計算が出ない書き方に置き換えれば、Transformer や LSTM でも動的形状を使えました。
また、LSTM のように Core ATen への分解で形が大きく変わるモデルは、ONNX より遅くなります。現時点では、次の使い分けがよさそうです。

- 静的形状のモデル → `.pt2` でそのまま使える
- 動的 batch / 系列長が必要 → `.pt2` なら、`sym_size` と `_operator.*` がグラフに出ない書き方に置き換える
  （`torch.export` 後の `ep.graph` を見れば、Unity に入れる前に確認できる）。置き換えが難しければ ONNX
- LSTM / GRU など、ONNX で専用演算になるモデル → ONNX の方が速い
- サイズを減らしたい → 読み込み後に Sentis の Float16 で量子化する。Uint8 はモデルによって予測が崩れるので、実データで Top-1 を確かめてから使う

## 参考

* [Sentis（Inference Engine）ドキュメント](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/index.html)
* [Export and convert a file to PyTorch（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/export-convert-torch.html)
* [Supported PyTorch operators（Sentis）](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/supported-torch-export-operators.html)
* [torch.export](https://docs.pytorch.org/docs/stable/export.html)
* [Imagenette（fast.ai）](https://github.com/fastai/imagenette)
* [Core ATen IR](https://docs.pytorch.org/docs/stable/torch.compiler_ir.html)
* [検証リポジトリ](https://github.com/ayutaz/unity-ai-inference-benchmark)

