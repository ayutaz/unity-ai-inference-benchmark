# 計測プロトコル

すべての数値は以下の手順で取ります。設定値は `BenchmarkConfig`（C#）と `common.native_bench.Config`（Python）が既定値として持ち、
`scripts/unity.py` の引数（`--warmup --iters --trials --import-trials`）で変えられます。変えた場合は結果 JSON の `config` に残ります。

## 共通

| 項目 | 値 |
|---|---|
| seed | 42（重みの初期化・入力・キャリブレーションデータ） |
| 入力 | `StreamingAssets/bench/<track>/<model>/inputs/*.npy`（Python が生成し、Unity / ネイティブ双方が同じファイルを読む） |
| Warmup | 20 回 |
| 計測 | 100 回 × 独立試行 5 回。試行ごとに Worker / Interpreter / Session を作り直す |
| 統計 | 500 サンプルをまとめた mean / std / p50 / p95 / p99（numpy の線形補間 percentile と同じ式を C# にも実装）、試行平均のばらつき |

## Unity（Sentis）

| 指標 | 定義 |
|---|---|
| import | `AssetDatabase.ImportAsset(ForceUpdate \| ForceSynchronousImport)` を 5 回。エラー / 警告ログも収集 |
| load | `ModelLoader.Load(ModelAsset)` を 5 回 |
| workerCreate | `new Worker(model, backend)` |
| first | Worker 作成直後の 1 回目（Schedule → 出力ダウンロード完了） |
| schedule | `worker.Schedule()` の呼び出しのみ（GPU では完了を待たない） |
| resident | 入力を Worker に設定済みの状態で Schedule → 全出力を `DownloadToArray` するまで（**主指標**） |
| e2e | 入力の Upload + Schedule + 全出力のダウンロード |
| download | 計算が終わった出力のダウンロードのみ |
| gpu | `CommandBuffer.ScheduleWorker` を `CustomSampler` で囲み GPU Recorder で読む（Player / PlayMode のみ） |
| GC Alloc | `ProfilerRecorder("GC Allocated In Frame")` の同一フレーム内差分 / 回 |
| RAM | プロセス Private Bytes（`K32GetProcessMemoryInfo`）と Unity の確保量（ロード前後・Worker 作成後・計測後） |
| VRAM | DXGI `IDXGIAdapter3::QueryVideoMemoryInfo` のプロセス単位ローカルメモリ（同上） |
| 誤差 | 参照出力（PyTorch/Keras FP32 eager・ONNX Runtime・LiteRT）との MAE / RMSE / 最大絶対誤差、分類は Top-1 一致 |

GPU が実デバイスでない場合（`SystemInfo.graphicsDeviceVendorID == 0x1414` や Microsoft Basic Render Driver）は
GPUCompute を実行せず、`skipped: true` と理由だけを記録します。

## ネイティブ基準（Python）

LiteRT `Interpreter`（`.tflite`）、ONNX Runtime CPU EP（`.onnx`）、`torch.export.load(...).module()`（`.pt2`）で、
同じ入力に対して set_tensor → invoke → get_tensor（相当）を計測します。スレッド数は 1 と既定（0）の 2 通り。
