# LiteRT（.tflite）直接インポートの検証

Sentis 2.6.1 の `LiteRTModelImporter`（`.tflite`）を、同じ重みの ONNX（tf2onnx）と LiteRT ネイティブ実行（ai-edge-litert の
`Interpreter`）と比べて検証する。生成: `uv run python -m litert.generate`。

## 変換

Keras 3 のモデルを `model.export(format="tf_saved_model")` で SavedModel にし、`tf.lite.TFLiteConverter.from_saved_model`
で変換する（[`python/litert/convert.py`](../../python/litert/convert.py)）。

| variant | 設定 | 生成されるテンソル型 |
|---|---|---|
| `fp32` | 既定 | FLOAT32 |
| `fp16` | `optimizations=[DEFAULT]`, `supported_types=[float16]` | 重みが FLOAT16 + `DEQUANTIZE` |
| `dynamic_range` | `optimizations=[DEFAULT]` | 重みが INT8（実行時に活性を動的量子化） |
| `int8_float_io` | 代表データ 100 件 + `TFLITE_BUILTINS_INT8` | INT8 + 入口の `QUANTIZE` / 出口の `DEQUANTIZE` |
| `int8_int8_io` | 上に加えて `inference_input_type/output_type=int8` | 入出力も INT8 |
| `fp32+sentis_fp16` / `fp32+sentis_uint8` | `fp32` を読み込んだ後に Sentis の `ModelQuantizer.QuantizeWeights` | Sentis 側の重みのみ量子化 |
| `onnx_fp32` | 同じ Keras モデルを tf2onnx（opset 17） | — |

`linear_relu` の `dynamic_range` は変換後のテンソル型が FLOAT32 のみで、INT8 の重みを含まない（重みが 16×8=128 要素と小さく、TFLiteConverter が量子化しなかったと考えられる）。

## シグネチャ選択の制限（実機で確認）

TFLiteConverter に 2 つのシグネチャ（`classify`, `embed`）を渡すと、**シグネチャごとに別のサブグラフ**ができる
（`tf.lite.experimental.Analyzer` で確認: `classify` → Subgraph#0、`embed` → Subgraph#1）。

Sentis の `LiteRTModelConverter` は

- 常に **Subgraph#0 だけ** を変換し、「Multiple subgraphs are not supported. Using the first subgraph.」と警告する
  （`Editor/LiteRT/LiteRTModelConverter.cs` 51 行付近）
- 入出力の対応付けには **選択したシグネチャのテンソル番号** をそのまま使う（同 97 行・1852 行付近）

ため、インスペクタで `embed` を選ぶと、`embed` の出力テンソル番号（T#3）が Subgraph#0 の T#3（重み定数 `matmul`,
形状 [8,16]）を指し、**エラーにならずに重み定数が出力として返る**。実測でも `embed` アセットの出力は
`features: [8, 16]` で、LiteRT の参照（[1, 8]）と一致しなかった。最初のシグネチャ（`classify`、既定値）は LiteRT と一致した。

→ 複数シグネチャの .tflite は、使うシグネチャごとに別ファイルへ変換する（`from_concrete_functions` に 1 つだけ渡す）のが安全。

## 計測結果（Unity Editor, CPU）

- 全件の表: [`results/summary/report_editor.md`](../../results/summary/report_editor.md)
- 図: [`results/figures/`](../../results/figures/)
- 考察を含む記事: [`articles/litert.md`](../../articles/litert.md)

要点:

- FP32 / FP16 は 6 モデルすべてでインポートと推論に成功した。LiteRT ネイティブとの最大絶対誤差は 1e-5 以下だった。
- FP16 の重みはインポート時に float32 へ展開される（`DEQUANTIZE` は float 入力のみ受け付ける `Identity` に変換される）。
  インポート後のサイズと速度は FP32 と同じ。
- 量子化パラメータ（scale / zero_point）を読む処理が変換器にない。そのため Dynamic Range / Full INT8 は、
  `linear_relu` の DRQ（INT8 テンソルなし）を除いてすべて失敗した（インポートで失敗、または推論時の `Conv.Execute` で NRE）。
- 大きいモデルでは tf2onnx 経由の ONNX より速い。MobileNetV3 は 8.7 ms 対 15.5 ms で、
  `HardSwish` が 1 レイヤーのまま残る（120 レイヤー対 205 レイヤー）。
- GPUCompute は未計測（`docs/plan.md` の「環境起因の未完了項目」）。
