# CLAUDE.md

Unity 6.7 + Sentis 2.6.1（`com.unity.ai.inference`）で PyTorch `.pt2` / LiteRT `.tflite` の直接インポートを検証し、
ONNX と比較するベンチマーク基盤。詳細は `docs/plan.md`（要件・計画・タスク）と `docs/research.md`（一次情報の調査）。

## 原則

- **実測していない値は書かない。** GPU が使えない環境の GPU 計測は `skipped` として記録し数値を出さない。
- 公式情報（同梱パッケージの `Documentation~` とソース、PyTorch / LiteRT 公式）を優先。未確認の機能を対応済みと書かない。
- TDD: Python は pytest、Unity は EditMode / PlayMode テストを先に書く。
- Python 依存は **`uv add`** で追加（pip 禁止）。`uv.lock` をコミット。
- 生成モデル（`UnityProject/Assets/Models/`）と入力・参照データ（`Assets/StreamingAssets/bench/`）はコミットしない。
- 区切りごとに commit + push。手順が増えたら `.claude/skills/` と docs を更新。

## 構成

| パス | 役割 |
|---|---|
| `python/common` | manifest（Unity と共有する JSON）、統計（numpy 線形補間の percentile）、誤差指標、npy、解析・グラフ |
| `python/pytorch` | モデル zoo・op probe・`torch.export`→Core ATen→`.pt2`、同一重みの ONNX、参照出力 |
| `python/litert` | Keras モデル・TFLiteConverter（FP32/FP16/DRQ/INT8）、LiteRT ネイティブ参照・計測 |
| `python/tests` | pytest |
| `UnityProject/Assets/Benchmark/Runtime` | 計測コア（Editor/Player 共通）: `BenchmarkRunner`, `ModelSuite`, `MemoryProbe`(DXGI VRAM), `Npy`, `Stats` |
| `UnityProject/Assets/Benchmark/Editor` | CLI 入口: `BenchmarkCli.RunEditor`, `BuildCli.BuildPlayer`, `ImportBenchmark` |
| `UnityProject/Assets/Benchmark/Tests` | EditMode / PlayMode テスト |
| `scripts/` | 一括実行 |
| `results/` | `raw/`（Unity JSON）→ CSV / Markdown / グラフ |

## よく使うコマンド

```bash
uv sync
uv run pytest -q                                  # Python テスト
uv run python -m pytorch.generate                 # .pt2/.onnx + 参照出力 + manifest
uv run python -m litert.generate                  # .tflite/.onnx + 参照出力 + manifest
uv run python scripts/unity.py test editmode      # Unity EditMode テスト（CLI）
uv run python scripts/unity.py bench              # Editor ベンチマーク → results/raw/
uv run python scripts/unity.py build && uv run python scripts/unity.py player
uv run python -m common.native_bench              # ネイティブ基準（LiteRT / ORT / torch.export）
uv run python -m common.analyze                   # CSV / Markdown / グラフ
uv run python -m common.realimages                # 実画像（Imagenette）評価の準備 → scripts/unity.py eval → --score
```

Unity Editor: `C:/Program Files/Unity/Hub/Editor/6000.7.0f1/Editor/Unity.exe`

## 記事（`articles/`）

- はてなブログ（ayousanz.hatenadiary.jp）向け。構成は 初めに / 開発環境 / … / 参考。最後の「まとめ」節は付けない。短く書く。
- URL は `[https://...:embed:cite]`（はてなの埋め込み記法）を 1 行ずつ書く。
- パッケージ名は「Sentis」（2.2〜2.3 は Inference Engine、2.4 で Sentis に戻った）。
- 数値は `results/summary/` の実測値だけを使う。推論時間は Player の値を載せる。

## 既知のハマりどころ

- Unity の Mono では `GC.GetAllocatedBytesForCurrentThread()` が常に 0。GC Alloc は `ProfilerRecorder("GC Allocated In Frame")` の同一フレーム内差分で測る。
- VRAM が枯渇していると D3D11/D3D12 のハードウェアデバイス作成が `0x8007000E` で失敗し、Unity は Microsoft Basic Render Driver（WARP）にフォールバックする。ログの `Renderer:` 行を必ず確認する。`MemoryProbe.HasHardwareGpu` が false の場合 GPU 計測はスキップされる。
- `-nographics` を付けると GPUCompute が使えない。
- torch.export: LSTM は Core ATen 分解でループ展開されるため系列長を動的にできない。動的形状は `sym_size.int`（名前付き出力）と `_operator.*` が Sentis で拒否される。回避策は `export.patch_for_dynamic_shapes`（バリアント `*_nosym`）。ONNX エクスポーターの動的 batch は `min=2` が必要な場合がある。
- Sentis の `.pt2` / `.tflite` インポーターは ONNX と違い動的次元を固定値に上書きする設定がない。
- `pytorch.generate` / `litert.generate` は manifest をトラック単位で置き換える（`--models` で一部だけ生成すると他が消える）。
- 一部だけ再計測するときは `bench --filter ... --out results/raw/patch_<name>_editor.json`（Player は `_player.json`）。`common.analyze` は本計測より新しい `patch_*` を id 単位で重ねる（計測条件が違うと拒否）。
- Sentis の LiteRT インポーターは Subgraph#0 しか変換しない。2 つ目以降のシグネチャを選ぶと誤った出力が警告だけで返る。
- torch は Sentis 2.6.1 の対応版 2.9.1 に固定（Dependabot から除外）。新しい torch は `torch-compat` ワークフローで静的に確認する。
- Unity 実行中（batchmode 含む）は同じプロジェクトで別の Unity CLI を起動できない（プロジェクトロック）。
- Release ビルドの Player では `GC Allocated In Frame` が常に 0（`DownloadToArray` 込みでも 0）。`common.analyze` は全件 0 のとき GC 列を空にする。Player で GC を測るなら Development Build が必要（速度は変わる）。
- Player はインポートしない（Editor でインポートに成功したモデルだけが `ModelRegistry` でビルドに入る）。レポートでは `not in build` と表示される。
- `*.generate` は manifest を置き換えるので `eval_set`（実画像評価）が消える。`common.realimages` を再実行する。
- Sentis の Uint8 重み量子化は per-tensor。BN を畳み込んだ MobileNet 系は実画像で崩れる（乱数入力の誤差では見えにくい）。
