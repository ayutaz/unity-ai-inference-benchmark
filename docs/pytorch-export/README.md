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
