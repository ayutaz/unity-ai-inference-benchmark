# PyTorch Export（.pt2）直接インポートの検証

Sentis 2.6.1 の `TorchModelImporter`（`.pt2`）を、同じ重みの ONNX（`ONNXModelImporter`）と比べて検証する。
手順の全体は [`docs/plan.md`](../plan.md)、一次情報は [`docs/research.md`](../research.md) を参照。

## 変換レシピ（Sentis ドキュメントの手順そのまま）

```python
ep = torch.export.export(model.eval(), example_inputs, dynamic_shapes=...)
ep = ep.run_decompositions(torch.export.default_decompositions())  # Core ATen へ分解
# Python int 引数を int32 範囲にクランプ（Sentis は int64 定数を int32 として扱う）
torch.export.save(ep, "model.pt2")
```

実装: [`python/pytorch/export.py`](../../python/pytorch/export.py)、生成: `uv run python -m pytorch.generate`。

## 検証バリアント

| variant | 内容 |
|---|---|
| `fp32_static` | 固定形状 |
| `fp32_dynamic` | batch を `Dim("batch", 1..16)` で動的化 |
| `fp32_dynamic_seq` | 系列長を動的化（LSTM / Transformer） |
| `fp16` / `bf16` | `model.half()` / `model.bfloat16()` を export（入力は float32 で渡す） |
| `onnx_fp32*` | 同じ重みを `torch.onnx.export(dynamo=True)` で ONNX 化（比較対象） |
| `probe_*/raw` と `/workaround` | Sentis が未対応・制限ありと明記している op の最小モデルと回避策 |

## torch のバージョン固定とセキュリティ勧告

- Sentis 2.6.1 の `TorchModelConverter` は `m_SupportedTorchVersion = "2.9.1"` を持ち、`.pt2` に記録された
  torch のバージョンが異なると **警告** を出す（エラーにはならない）。このため本リポジトリは
  `torch==2.9.1` / `torchvision==0.24.1`（CPU wheel）に固定している。
- GitHub の Dependabot は torch < 2.10 に対するセキュリティ勧告を検出する。勧告の多くは信頼できない
  ファイルを `torch.load` / `torch.export.load` で読み込む場合の問題である。本リポジトリでは
  **自分で生成したモデルしか読み込まない**（外部から取得した `.pt2` / `.pt` を読まない）運用でリスクを避け、
  Dependabot の自動更新から torch / torchvision を除外している（[`.github/dependabot.yml`](../../.github/dependabot.yml)）。
- 新しい torch への追従は [`.github/workflows/torch-compat.yml`](../../.github/workflows/torch-compat.yml) が週次で
  確認する。最新の torch でモデル群と probe を export し、固定版（2.9.1）との Core ATen op 差分と
  Sentis の対応 op 一覧（静的チェック）との差分を Job Summary に出す。
  **これは静的チェックで、Unity での実インポートは行わない。** 新しい torch で作った `.pt2` を実際に Unity で
  読む検証はローカルで行う必要がある。

## 動的形状の制限と回避策（実機で確認）

`Dim("batch")` で batch を動的にした `.pt2` は、グラフ内で batch を使った形状計算があるとインポートに失敗する。

| 失敗の形 | 原因になる書き方 | 該当したモデル |
|---|---|---|
| `torch.ops.aten.sym_size.int: Named symbolic ints are not supported` | `torch.flatten(x, 1)` など、batch のサイズを取り出して `view` に渡すもの | cnn, resnet18, mobilenet_v3_small（動的 batch）、transformer（動的系列長） |
| `Model contains unsupported operator(s): _operator.mul` | batch と他の次元の積を計算するもの（LSTM / MultiheadAttention 内部の reshape） | lstm, transformer（動的 batch） |

`sym_size.int` の出力は `.pt2`（torch 2.9.1）の `model.json` では `{"as_sym_int": {"as_name": "sym_size_int_1"}}` と
名前付きで書かれる。Sentis の `TorchModelConverter.SetOutputSymInt` は `kind != "as_name"` を要求するため
（`Editor/Torch/TorchModelConverter.cs` 316 行付近）、`sym_size.int` を含むグラフはこの検査で必ず止まる。

形状計算が出ない Linear / MLP（`linear_relu`, `mlp`）の動的 batch はインポートでき、batch=4 の入力でも PyTorch と一致した。

### 回避策: グローバルプールを `mean` に置き換える

`AdaptiveAvgPool2d(1)` + `torch.flatten(x, 1)` を `x.mean(dim=(2, 3))` に置き換えると、`sym_size` も `view` も出なくなる
（`flatten(x, 1)` は 2 次元テンソルに対して何も出力しない）。torchvision のモデルでもモジュールの差し替えだけで済む。

```python
class GlobalMeanPool(torch.nn.Module):
    def __init__(self, keepdim):
        super().__init__()
        self.keepdim = keepdim

    def forward(self, x):
        return x.mean(dim=(2, 3), keepdim=self.keepdim)

model = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
model.avgpool = GlobalMeanPool(keepdim=False)   # ヘッドだけ 2 次元に。SE ブロック内のプールは keepdim=True で置き換える
```

実装は [`export.patch_global_pool`](../../python/pytorch/export.py)、バリアント名は `fp32_dynamic_nosym`。

## 計測結果（Unity Editor, CPU）

- 全件の表: [`results/summary/report_editor.md`](../../results/summary/report_editor.md)（状態マトリクス・詳細・失敗理由・Sentis レイヤー構成）
- 図: [`results/figures/`](../../results/figures/)
- 考察を含む記事: [`articles/pytorch-export.md`](../../articles/pytorch-export.md)

要点:

- 静的形状の 7 モデルはすべてインポートでき、PyTorch（FP32 eager）との最大絶対誤差は 1e-8〜1e-5 だった。
- FP16 / BF16 の `.pt2` は float32 として取り込まれるため、サイズも推論時間も FP32 と同じ。誤差だけが増える。
- LSTM は Core ATen 分解で時間方向に展開される（765 レイヤー）。そのため ONNX（10 レイヤー）の約 7 倍遅い（14.4 ms 対 2.0 ms）。
- `.pt2` のインポートは ONNX より遅い（ResNet18 で 7.4 s 対 1.2 s）。
- GPUCompute は未計測（`docs/plan.md` の「環境起因の未完了項目」）。
