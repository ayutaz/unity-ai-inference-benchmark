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
| GC Alloc | 計測ループ前後の `GC.GetAllocatedBytesForCurrentThread()` 差分 / 回 |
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
- [ ] 5. 共通基盤
  - [ ] 5.1 Python: 統計・誤差指標・manifest・npy（pytest 先行）
  - [ ] 5.2 Unity: npy 読込・統計・計測コア・結果出力（EditMode テスト先行）
  - [ ] 5.3 Unity: インポート計測・グラフダンプ・VRAM/RAM/GC 計測
  - [ ] 5.4 Unity: Player ビルド・Player 実行入口
- [ ] 6. PyTorch 直接インポート検証（モデル生成→Unity）
- [ ] 7. LiteRT 直接インポート検証（量子化含む）
- [ ] 8. ONNX との比較
- [ ] 9. 全テスト・ベンチマーク実行（Editor / Player、CPU / GPUCompute）
- [ ] 10. 結果分析・グラフ生成
- [ ] 11. 技術記事 2 本
- [ ] 12. README・再現手順、GitHub Actions
