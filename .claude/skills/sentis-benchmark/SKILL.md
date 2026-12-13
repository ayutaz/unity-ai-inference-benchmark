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

## 2. Unity（CLI）

```bash
uv run python scripts/unity.py test editmode
uv run python scripts/unity.py test playmode
uv run python scripts/unity.py bench --filter pytorch/   # Editor: インポート/ロード/推論計測
uv run python scripts/unity.py build                     # Standalone (DX12)
uv run python scripts/unity.py player --filter pytorch/  # Player 計測（GPU タイマー含む）
```

`-uaibFilter` は id の部分一致（カンマ区切り）。計測条件は `-uaibWarmup 20 -uaibIters 100 -uaibTrials 5`（既定）。

## 3. 解析

```bash
uv run python -m common.analyze   # results/*.csv, results/*.md, results/figures/*.png
```

## モデルを追加するとき

- PyTorch: `python/pytorch/models.py` の `ZOO` に `ModelSpec` を追加（入力 shape・名前・task）。op 単体の検証は `probes.py` に raw / workaround の対で追加し、`python/tests/test_pytorch_export.py` が自動で検証する。
- LiteRT: `python/litert/models.py` に Keras モデルを追加。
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
