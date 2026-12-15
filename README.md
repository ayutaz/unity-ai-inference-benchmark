# unity-ai-inference-benchmark

Unity 6.7 + **Sentis 2.6.1**（`com.unity.ai.inference`）で、ONNX を経由せずに

- PyTorch の **`torch.export` → `.pt2`**
- **LiteRT（TensorFlow Lite）の `.tflite`**（FP32 / FP16 / Dynamic Range / Full INT8）

を直接インポートして推論できるかを検証し、**同じモデル・同じ重み・同じ入力の ONNX** と比較するベンチマーク基盤です。

- 調査（一次情報）: [`docs/research.md`](docs/research.md)
- 要件・計画・タスク: [`docs/plan.md`](docs/plan.md)
- 結果: [`docs/pytorch-export/`](docs/pytorch-export/README.md)、[`docs/litert/`](docs/litert/README.md)、[`results/`](results/)
- 記事: [`articles/pytorch-export.md`](articles/pytorch-export.md)、[`articles/litert.md`](articles/litert.md)、[`articles/sentis-quantization.md`](articles/sentis-quantization.md)（Sentis の重み量子化）

> 実測していない値は載せません。GPU が使えない状態で取った GPUCompute の結果は `skipped` として記録し、数値を出しません。

## 主な結果（Unity 6.7 + Sentis 2.6.1、CPU バックエンド）

全件の表は [`results/summary/`](results/summary/)、図は [`results/figures/`](results/figures/) にあります。

| 項目 | 結果 |
|---|---|
| `.pt2`（静的形状） | 7 モデルすべてでインポート・推論に成功。PyTorch との最大絶対誤差は 1e-8〜1e-5 |
| `.pt2`（動的形状） | `sym_size.int` / `_operator.mul` が未対応で、そのままではほぼ失敗する。形状計算が出ない書き方に置き換えれば、CNN / ResNet18 / MobileNetV3 / LSTM / Transformer の動的 batch と Transformer の動的系列長が動く（PyTorch と一致） |
| `.pt2` の速度 | ONNX と同程度か遅い。LSTM は時間方向に展開されるため（765 レイヤー）約 7 倍遅い |
| `.tflite` FP32 / FP16 | 6 モデルすべてで成功。LiteRT との最大絶対誤差は 1e-5 以下。FP16 の重みは float32 に展開される |
| `.tflite` 量子化（DRQ / INT8） | 量子化パラメータを扱えず、ほぼすべて失敗する（インポートで失敗、または推論時に NRE） |
| `.tflite` 複数シグネチャ | 2 つ目以降のシグネチャを選ぶと、警告だけで誤った出力（重み定数）が返る |
| Standalone Player（IL2CPP） | Editor（Mono）の約半分の時間（全 115 件の中央値）。誤差は Editor と一致し、形式間の速さの関係も同じ |
| Sentis 側の量子化（`ModelQuantizer`） | サイズは 1/2・1/4 になるが、CPU では遅くなる。保存して読み直さないと推論で例外になる |
| 実画像での Top-1（Imagenette 100 枚） | FP32 / FP16 / BF16 の `.pt2`、FP32 / FP16 の `.tflite`、ONNX、動的形状の回避策は参照（PyTorch / Keras）とほぼ同じ予測（一致 96〜100/100）。Sentis の Uint8 重み量子化は MobileNet 系で正解率 0.01 以下に崩れる（BN を畳み込んだ Conv を per-tensor で量子化するため）。Editor と Player で同じ結果 |

### 今回計測していないもの

- **Standalone Player の GC Alloc:** Release ビルドでは `ProfilerRecorder("GC Allocated In Frame")` が 0 しか返さないため、未計測として扱っています（Editor では計測済み）。

- **GPUCompute（Editor / Player）、GPU タイマー、VRAM:** 検証時に VRAM が枯渇していて（16194 / 16376 MiB）、
  D3D11 / D3D12 のデバイス作成が `0x8007000E` で失敗したためです。Unity が WARP で起動していたので、`skipped` として記録しています。
- **ネイティブ実行（LiteRT / ONNX Runtime / torch.export）の推論時間:** 計測スクリプト（`common.native_bench`）は実装・テスト済みですが、
  全件の計測は見送りました。出力の一致（参照出力との誤差）は確認しています。

## 構成

```
python/common    manifest（Unity と共有する JSON）・統計・誤差指標・ネイティブ計測・解析とグラフ
python/pytorch   モデル群・op probe・torch.export→Core ATen→.pt2・同じ重みの ONNX・参照出力・torch 互換チェック
python/litert    Keras モデル・TFLiteConverter（5 種の精度）・シグネチャ・tf2onnx・LiteRT 参照出力
python/tests     pytest
UnityProject/Assets/Benchmark/Runtime  計測コア（Editor / Player 共通）
UnityProject/Assets/Benchmark/Editor   CLI の入口（インポート計測・ベンチマーク・Player ビルド）
UnityProject/Assets/Benchmark/Tests    EditMode / PlayMode テスト
scripts/unity.py                       Unity CLI の一括実行
benchmarks/                            計測プロトコル
results/                               raw JSON → CSV / Markdown / グラフ
.github/workflows                      lint・テスト・torch 互換チェック・モデル生成
```

## 動作環境（検証に使ったもの）

| 項目 | バージョン |
|---|---|
| OS | Windows 11 |
| Unity | 6000.7.0f1（Unity 6.7） |
| Sentis | `com.unity.ai.inference` 2.6.1 |
| Python | 3.14（uv で管理） |
| PyTorch | 2.9.1+cpu（Sentis 2.6.1 の対応バージョンに合わせて固定。理由は [docs/pytorch-export](docs/pytorch-export/README.md#torch-のバージョン固定とセキュリティ勧告)） |
| TensorFlow / Keras | 2.22.0 / 3.16.0 |
| LiteRT（Python） | ai-edge-litert 2.4.1 |
| ONNX / ONNX Runtime | 1.23.2 / 1.32.0 |
| CPU / GPU | Ryzen 9 5900X / RTX 4070 Ti SUPER 16GB |

## 再現手順

### 1. Python 側（モデル生成）

```bash
uv sync
uv run pytest -q                       # Python テスト
uv run python -m pytorch.generate      # .pt2 / .onnx / 参照出力 / manifest
uv run python -m litert.generate       # .tflite / .onnx / 参照出力 / manifest
uv run python -m common.native_bench   # ネイティブ基準（LiteRT / ONNX Runtime / torch.export）
```

生成物は `UnityProject/Assets/Models/`（モデル）と `UnityProject/Assets/StreamingAssets/bench/`（入力・参照出力・
`manifest.json`）に出力します。どちらもコミットしません。GitHub Actions の `models` ワークフローの artifact
（`unity-bench-inputs`）をダウンロードして同じ場所に展開しても構いません。

### 2. Unity 側（CLI）

Unity Editor のパスは `ProjectSettings/ProjectVersion.txt` から自動で決まります（環境変数 `UNITY_EDITOR` で上書き可）。

```bash
uv run python scripts/unity.py test editmode     # EditMode テスト
uv run python scripts/unity.py test playmode     # PlayMode テスト（GPU タイマー）
uv run python scripts/unity.py bench             # インポート計測 + Editor ベンチマーク → results/raw/
uv run python scripts/unity.py build             # Standalone Player（IL2CPP）
uv run python scripts/unity.py player            # Player ベンチマーク → results/raw/
uv run python scripts/unity.py eval [--player]   # 実画像評価（下記）→ results/tmp/eval_*.json
```

`--filter litert/mobilenet` のように ID の部分文字列で対象を絞れます。`-nographics` は付けません
（GPUCompute が使えなくなるため）。実行前に `nvidia-smi` で VRAM に空きがあることと、ログの
`Renderer:` 行が実 GPU になっていることを確認してください。VRAM が枯渇していると Unity は
Microsoft Basic Render Driver で起動し、GPUCompute の計測は `skipped` になります。

### 3. 解析

```bash
uv run python -m common.analyze        # results/summary/*.csv, summary.json, results/figures/*.png
```

### 4. 実画像での Top-1（任意）

```bash
uv run python -m common.realimages     # Imagenette をダウンロードし、入力・参照出力を作って manifest に eval_set を追加
uv run python scripts/unity.py eval    # Editor（--player で Player。Player は eval_set 追加後にビルドし直す）
uv run python -m common.realimages --score results/tmp/eval_editor.json results/tmp/eval_player.json
uv run python -m pytorch.sentis_uint8  # Sentis の Uint8 量子化を PyTorch で再現
```

画像は `.cache/imagenette/` に置き、コミットしません（集計値の `results/summary/eval_realimages_*.md` だけを置いています）。
`pytorch.generate` / `litert.generate` を実行し直すと `eval_set` は消えるので、`common.realimages` も実行し直してください。

## 計測の要点

詳細は [`benchmarks/README.md`](benchmarks/README.md)。

- Warmup 20 回、計測 100 回 × 独立試行 5 回（試行ごとに Worker を作り直す）、seed 42。
- `resident`（入力を常駐させて Schedule → 出力ダウンロード完了まで）を主指標にし、`schedule`（Schedule 呼び出しのみ）、
  `e2e`（入力アップロード込み）、`download`（出力ダウンロードのみ）、`gpu`（GPU タイマー、Player / PlayMode のみ）を分けて記録します。
- 数値誤差は PyTorch / Keras（FP32 eager）・ONNX Runtime・LiteRT の参照出力と比べ、MAE / RMSE / 最大絶対誤差 / Top-1 一致を出します。

## 学習済み重み

ResNet18 / MobileNetV3-Small（torchvision）と MobileNetV2 / MobileNetV3-Small（Keras Applications）の学習済み重みを
実行時にダウンロードして使います。重みはそれぞれの配布元のライセンスに従います（リポジトリには含めません）。
