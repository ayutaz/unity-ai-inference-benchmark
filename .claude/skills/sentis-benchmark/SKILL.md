---
name: sentis-benchmark
description: unity-ai-inference-benchmark でモデル生成→Unityインポート→Sentis推論ベンチマーク→解析までを再現する手順。モデル追加、ベンチ再実行、Unity CLIテスト、Playerビルド、結果解析を行うときに使う。
---

# Sentis ベンチマークの実行手順

## 0. 前提チェック

1. `nvidia-smi` で VRAM に空きがあること（枯渇していると Unity が WARP にフォールバックし GPU 計測不能）。
2. Unity ログの `Renderer:` が NVIDIA GPU であること。`Microsoft Basic Render Driver` なら GPU 計測は無効。
3. `uv sync` 済み。

## 1. モデル生成（Python / uv）

```bash
uv run python -m pytorch.generate            # --models resnet18 --variants fp32_static などで絞り込み可
uv run python -m litert.generate
```

出力:
- `UnityProject/Assets/Models/<track>/<model>/<variant>.{pt2,tflite,onnx}`
- `UnityProject/Assets/StreamingAssets/bench/<track>/<model>/{inputs,refs}/*.npy`
- `UnityProject/Assets/StreamingAssets/bench/manifest.json`（Unity はこれだけを読む）
- `results/python/*.json`（変換時間・演算子一覧・Sentis 対応の静的判定）

注意: `generate` は manifest 内の **トラック単位で全エントリを置き換える**。`--models` で一部だけ生成すると
そのトラックの他のモデルが manifest から消えるので、本番の manifest を作るときは全モデルで実行する。

FP32 エントリ（`pytorch/*/fp32_static`, `litert/*/fp32`）からは `+sentis_fp16` / `+sentis_uint8` の派生エントリが
自動で作られる（同じアセットを読み、Unity 側で `ModelQuantizer.QuantizeWeights` を適用）。

ネイティブ基準（LiteRT / ONNX Runtime / torch.export）:

```bash
uv run python -m common.native_bench          # results/python/native_local.json（threads 1 と既定）
```

最新 torch の互換性（静的チェック）は GitHub Actions の `torch-compat`（週次・手動）で確認する。
ローカルでは `uv run python -m pytorch.compat`。

## 2. Unity（CLI）

```bash
uv run python scripts/unity.py test editmode
uv run python scripts/unity.py test playmode
uv run python scripts/unity.py bench --filter pytorch/   # Editor: インポート/ロード/推論計測
uv run python scripts/unity.py build                     # Standalone (DX12)
uv run python scripts/unity.py player --filter pytorch/  # Player 計測（GPU タイマー含む）
```

Player の注意:
- `build` は IL2CPP / Release（`BuildOptions.None`）で、全件のビルドに約 5 分かかる。
- ビルドに入るのは、Editor でインポートに成功したモデルだけ（`ModelRegistry`）。先に `bench` を実行しておく。
- 全件の計測は約 12 分（CPU のみの場合）。Release ビルドでは GC を測れない（`analyze` が GC 列を空にする）。

`-uaibFilter` は id の部分一致（カンマ区切り）。計測条件は `-uaibWarmup 20 -uaibIters 100 -uaibTrials 5`（既定）。

## 3. 解析

```bash
uv run python -m common.analyze   # results/summary/{models,runs}_<label>.csv, report_<label>.md, summary.json, results/figures/*.png
```

`report_<label>.md` にトラック別の表（インポート成否・CPU/GPU 時間・誤差）と失敗一覧（エラーメッセージ + Sentis 内の
スタック先頭）が出る。記事や docs の数値はここから転記する（手で計算した値を書かない）。

## 4. 実画像での Top-1（Imagenette）

```bash
uv run python -m common.realimages            # 画像取得（.cache/、コミットしない）→ 入力・参照出力 → manifest に eval_set
uv run python scripts/unity.py eval           # Editor → results/tmp/eval_editor.json + _outputs/
uv run python scripts/unity.py build && uv run python scripts/unity.py eval --player
uv run python -m common.realimages --score results/tmp/eval_editor.json results/tmp/eval_player.json
```

- 対象は学習済みの画像分類（pytorch: resnet18 / mobilenet_v3_small、litert: mobilenet_v2 / mobilenet_v3_small / efficientnet_lite0）の float 入力エントリ。
- Unity は 1 枚ずつ batch 1 で推論し、出力を npy に書くだけ。採点（正解率・参照との Top-1 一致・最大誤差）は Python。
- `*.generate` を実行し直すと `eval_set` が消えるので `common.realimages` も再実行する。Player は manifest とデータをビルド時に取り込むので再ビルドが必要。

## モデルを追加するとき

- PyTorch: `python/pytorch/models.py` の `ZOO` に `ModelSpec` を追加（入力 shape・名前・task）。op 単体の検証は `probes.py` に raw / workaround の対で追加し、`python/tests/test_pytorch_export.py` が自動で検証する。
- LiteRT: `python/litert/models.py` に Keras モデルを追加。ランダム初期化の深いモデルは出力が潰れやすいので
  `calibrate_batchnorm` を通し、参照出力の `std` が極端に小さくないか確認する（EfficientNet-Lite0 で 1e-11 になった前例あり）。
- C# 側の変更は不要（manifest 駆動）。

## 計測値の意味（InferenceResult）

| 項目 | 意味 |
|---|---|
| `schedule` | `Worker.Schedule()` の戻りまで（CPU 側の発行コスト） |
| `resident` | 入力を Backend 常駐のまま Schedule→全出力 Download 完了まで（推論完了まで同期） |
| `e2e` | 入力 Upload＋Schedule＋Download |
| `download` | 計算済み出力の Download のみ |
| `gpu` | CommandBuffer + GPU Recorder のタイムスタンプ（Player/PlayMode のみ） |
| `gcAllocBytesPerSchedule` | Schedule 1 回あたりの GC Alloc |

## 既知の Sentis 2.6.1 の挙動（実測で確認済み）

- LiteRT: 複数シグネチャの .tflite は Subgraph#0 しか変換されず、2 つ目以降のシグネチャを選ぶと別テンソル
  （重み定数など）が黙って出力される。`docs/litert/README.md` 参照。
- LiteRT: `QUANTIZE` 未対応（int8_float_io はインポート失敗）。INT8 重みの `FULLY_CONNECTED` は
  「not supported with type Int」でインポート失敗。MobileNetV3 の INT8 モデルは最初の `MUL`（SE の hard-sigmoid: float 扱いの活性値 × Int 扱いの int8 定数）で `Mul.InferPartial` が NRE。DRQ の Conv は `Conv.Execute` の `as Tensor<float>` が null で NRE。DRQ は 1024 要素以上の重みだけ INT8（SavedModel 経路）。
- `ModelQuantizer` Uint8: Conv / Dense / MatMul / Gather の定数（重みと bias）をテンソル単位の非対称 uint8 で量子化（`QuantizeConstantsPass.cs`）。BN は Conv に畳み込み済みなので、MobileNet 系は最初の Conv で外れ値チャネルが出て実画像の Top-1 が 0.01 以下になる（`pytorch.sentis_uint8` で再現）。乱数入力の誤差だけでは気づきにくい。
