# UnityでONNXを使わずPyTorchモデルを直接動かす【Sentis 2.6】

## はじめに

Unity の推論エンジン Sentis（パッケージ名 `com.unity.ai.inference`）は、2.5 から PyTorch の `torch.export` で書き出した
`.pt2` ファイルを直接インポートできるようになりました。これまでは PyTorch → ONNX → Unity という経路が定番でしたが、
ONNX エクスポートを挟まずに Unity へ持ち込めます。

本記事では Unity 6.7 + Sentis 2.6.1 で、`.pt2` の直接インポートがどこまで実用になるかを検証します。
同じモデル・同じ重み・同じ入力の ONNX と並べて、インポートの成否、数値誤差、推論時間、メモリを比べました。

検証に使ったコードはすべて GitHub に置いています。

- https://github.com/ayutaz/unity-ai-inference-benchmark

<!-- RESULTS:summary -->

## 開発環境

| 項目 | バージョン |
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

<!-- RESULTS:body -->
