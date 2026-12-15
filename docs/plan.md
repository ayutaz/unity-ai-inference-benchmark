# 要件定義・実装計画・タスクリスト

## 1. 目的

Unity 6.7 + Sentis 2.6.1 で、ONNX を経由せずに

1. PyTorch `torch.export` の `.pt2`
2. LiteRT（TensorFlow Lite）の `.tflite`

を直接インポートして推論できるかを検証し、ONNX 経由と同一モデル・同一重み・同一入力で比較する。
結果は技術記事 2 本にまとめる。基盤は今後の推論検証にも再利用できる形にする。

## 2. 要件

### 機能要件

| ID | 要件 |
|---|---|
| F1 | Python（uv）でモデル生成・変換・参照推論（PyTorch / ONNX Runtime / LiteRT）を再現可能に実行できる |
| F2 | 生成物は `manifest.json` に記録し、Unity 側はそれだけを読んで全モデルを処理する（モデル追加時に C# 変更不要） |
| F3 | Unity CLI（batchmode）でインポート計測・推論ベンチマーク・EditMode/PlayMode テスト・Player ビルドを実行できる |
| F4 | Standalone Player でも同じベンチマークを実行し、結果を JSON で書き出す |
| F5 | 結果を JSON / CSV / Markdown で保存し、グラフを自動生成する |
| F6 | 失敗（変換失敗・インポート失敗・推論失敗）もエラー内容付きで記録する |

### 計測要件

| 指標 | 計測方法 |
|---|---|
| 変換時間 | Python 側で export / convert 呼び出しを `perf_counter` で計測 |
| インポート時間 | `AssetDatabase.ImportAsset(ForceUpdate \| ForceSynchronousImport)` を 5 回計測 |
| ロード時間 | `ModelLoader.Load(ModelAsset)` |
| 初回推論時間 | Worker 作成直後の 1 回目（Schedule→出力ダウンロード完了まで） |
| 平均・p50/p95/p99 | Warmup 20 回、計測 100 回 × 独立試行 5 回（試行ごとに Worker 再作成） |
| GPU 時間の分離 | (a) `schedule`：Schedule 呼び出しのみ、(b) `resident`：入力を GPU 常駐させた状態で Schedule→出力 Download 完了、(c) `e2e`：入力 Upload＋Schedule＋Download、(d) `download`：完了済み出力の Download のみ、(e) `gpu`：CommandBuffer＋GPU タイマー（Player/PlayMode のみ、取得できない場合は null と理由を記録） |
| RAM | プロセス Private Bytes と Unity 総確保量（ロード前後・推論後） |
| VRAM | DXGI `IDXGIAdapter3::QueryVideoMemoryInfo` によるプロセス単位のローカルメモリ使用量（ロード前後・推論後） |
| GC Alloc | `ProfilerRecorder("GC Allocated In Frame")` の同一フレーム内差分 / 回（Unity の Mono では `GC.GetAllocatedBytesForCurrentThread()` が常に 0 のため） |
| モデルサイズ | ソースファイルサイズ、Sentis シリアライズ後サイズ |
| 数値誤差 | MAE / RMSE / 最大絶対誤差 / Top-1 一致（分類モデル）を、PyTorch・ONNX Runtime・LiteRT の参照出力と比較 |
| 成功率 | インポート成功率・推論成功率（モデル×Backend） |
| グラフ構造 | ロード後（＝Sentis の最適化後）のレイヤー種別ヒストグラム・レイヤー数・定数数/サイズ |

### 非機能要件

- Seed 42、同一重み、同一入力。依存とモデル重みはバージョン固定（`uv.lock`、torchvision/Keras の重みは名前で固定）。
- 生成モデルは Git にコミットしない（`scripts/` から再生成）。
- 実測していない値は書かない。CI（GitHub Actions）の計測値はローカル実機と混ぜない。

## 3. アーキテクチャ

```
python/ (uv)                          UnityProject/
  common/   manifest・統計・指標・レポート     Assets/Benchmark/Runtime  計測コア（Editor/Player 共通）
  pytorch/  モデル定義・export・参照推論      Assets/Benchmark/Editor   CLI 入口・インポート計測・ビルド
  litert/   モデル定義・convert・参照推論     Assets/Benchmark/Tests    EditMode / PlayMode テスト
  tests/    pytest                         Assets/Models (生成物, git管理外)
                                           Assets/StreamingAssets/bench (入力・参照・manifest, git管理外)
scripts/  一括実行（PowerShell / Python）
results/  raw(JSON) → 集計(CSV/MD) → グラフ(PNG)
```

データフロー:

1. `python -m pytorch.generate` / `python -m litert.generate` → モデル・入力 `.npy`・参照出力 `.npy`・`manifest.json`
2. Unity（Editor batchmode）: `UAIB.Editor.BenchmarkCli.RunEditor` → `results/raw/unity_editor_*.json`
3. Unity Player: `UAIB.Editor.BuildCli.BuildPlayer` → Player 実行 → `results/raw/unity_player_*.json`
4. `python -m common.analyze` → CSV / Markdown / グラフ

## 4. 検証マトリクス

### PyTorch（.pt2 と同一重みの .onnx）

| モデル | バリアント |
|---|---|
| linear_relu, mlp, cnn, lstm, transformer, resnet18, mobilenet_v3_small | `fp32_static`, `fp32_dynamic`（batch 可変）, `fp16`, `bf16`, `onnx_fp32` |
| 最小モデル（op probe） | 非対応演算子ごとの「そのまま」版と「回避策」版 |

### LiteRT（.tflite と同一重みの .onnx）

| モデル | バリアント |
|---|---|
| linear_relu, mlp, cnn, mobilenet_v2, mobilenet_v3_small, efficientnet_lite0 | `fp32`, `fp16`, `dynamic_range`, `int8_float_io`, `int8_int8_io`, `onnx_fp32` |
| signature_model | 2 シグネチャを持つモデルでのシグネチャ選択 |

## 5. タスクリスト

- [x] 1. リポジトリと開発環境の確認
- [x] 2. 公式ドキュメント・同梱ソースの調査（`docs/research.md`）
- [x] 3. 要件定義・実装計画・タスクリスト（本書）
- [x] 4. Sentis 導入（`com.unity.ai.inference@2.6.1`）
- [x] 5. 共通基盤
  - [x] 5.1 Python: 統計・誤差指標・manifest・npy（pytest 先行）
  - [x] 5.2 Unity: npy 読込・統計・計測コア・結果出力（EditMode テスト先行）
  - [x] 5.3 Unity: インポート計測・グラフダンプ・VRAM/RAM/GC 計測
  - [x] 5.4 Unity: Player ビルド・Player 実行入口
- [x] 6. PyTorch: モデル生成（83 エントリ、export 成功 81。Sentis 量子化バリアントを含む）
- [x] 7. LiteRT: モデル生成（51 エントリ、FP32/FP16/DRQ/INT8×2、シグネチャ、Sentis 量子化バリアント）
- [x] 7.1 ネイティブ基準の計測スクリプト `common.native_bench`（実装・テスト済み。全件計測は今回スキップ）
- [x] 8. Unity Editor ベンチマーク（134 エントリ。インポート 104/132、CPU 推論 102/104。GPU は下記の理由で未計測）
- [x] 9. Standalone Player ベンチマーク（IL2CPP / Release、104 エントリ、CPU 推論 102/104、705 s。GPU は未計測。Release ビルドのため GC は未計測）
- [x] 10. 結果分析・グラフ生成（`common.analyze`）
- [x] 11. 技術記事 2 本（`articles/`。`.pt2` / `.tflite`。Sentis の重み量子化は記事にせず docs に残す。Editor・Player の結果を反映。ネイティブ推論時間は今回スキップ）
- [x] 12. GitHub Actions（lint/test、torch-compat、models artifact、dependabot）
- [x] 13. README・再現手順

### 追加調査（完了）

- [x] A1. 動的形状: Transformer（MultiheadAttention の head 分割、3 次元 Linear）と LSTM（`zeros(B, H)`、`stack`）が `sym_size` / `_operator.mul` を生むことを特定。
  `export.patch_for_dynamic_shapes` で置き換え、Transformer の動的 batch / 系列長、LSTM の動的 batch を Editor / Player で確認（PyTorch と一致）
- [x] A2. DRQ の `Conv.Execute` NRE: `Conv.Execute` が Int の重みを `as Tensor<float>` で取り出して null になる（ソースで確認）
- [x] A3. DRQ のしきい値: SavedModel 経路で 1024 要素以上が INT8（実測、回帰テストあり）
- [x] A4. MobileNetV3 INT8 の `MUL` NRE: SE の hard-sigmoid（float 扱いの活性値 × Int 扱いの int8 定数）で `Mul.InferPartial` が null を受け取る
- [x] A5. 記事をブログの書き方に合わせて整理
- [x] A6. 実画像（Imagenette val 100 枚）で Top-1 を評価（`common.realimages`、`scripts/unity.py eval`、Editor / Player）。Sentis Uint8 の崩れを `pytorch.sentis_uint8` で再現
- [x] A7. Dependabot の PR 3 件（setup-uv 7 / checkout 7 / upload-artifact 7）をマージ
- [x] A8. 記事 2 本を簡潔に書き直し（まとめ節なし、URL ははてなの埋め込み記法）。Sentis の重み量子化は単独記事にせず、結果は docs に残す

**検証は 2026-12-15 で完了。** 残りは下の環境起因の項目（GPU）だけです。

### 環境起因の未完了項目

- **GPUCompute の計測**: 実行時点で GPU の VRAM が 16194/16376 MiB 使用済みで、`D3D11CreateDevice(HARDWARE)` /
  `D3D12CreateDevice` が `0x8007000E`（E_OUTOFMEMORY）で失敗し、Unity は Microsoft Basic Render Driver（WARP）で
  起動する。WARP 上の GPUCompute は実 GPU の性能ではないため、計測せず `skipped` として記録する。
  VRAM が空いたら `scripts/unity.py bench`（Editor）/ `build` + `player` を再実行すれば GPUCompute も計測される。

### 今後の候補（未着手）

- GPU 編: `.pt2` の LSTM（765 レイヤー）と `.tflite` 対 ONNX を GPUCompute で比べる（VRAM が空いてから）
- 実際のモデル（以前 ONNX で動かした TTS など）を `.pt2` でインポートしてみる
