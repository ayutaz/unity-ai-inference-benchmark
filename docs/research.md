# 事前調査（Sentis 2.6.1 / PyTorch Export / LiteRT）

調査日: 2026-12-13
一次情報: Unity 6000.7.0f1 に同梱されている `com.unity.ai.inference-2.6.1.tgz`（`Editor/Data/Resources/PackageManager/Editor/`）の
`Documentation~`・`CHANGELOG.md`・Editor ソースコード、および各公式ドキュメント。

> このドキュメントの「確認方法」列が **ドキュメント** のものはドキュメントの記述のみ、**ソース** はインポーターの実装を読んで確認したもの、
> **実測** は本リポジトリのテスト・ベンチマークで確認したものを表す。実測結果は `results/` と `docs/pytorch-export/` `docs/litert/` を参照。

## 1. Sentis 2.6.1 の概要

| 項目 | 内容 | 確認方法 |
|---|---|---|
| パッケージ名 | `com.unity.ai.inference`（表示名 Sentis）。2.2〜2.3 は "Inference Engine" 名、2.4 で再び Sentis に改名 | ドキュメント（whats-new.md） |
| 2.6.1 リリース | 2026-04-02（ドキュメント修正のみ）。機能面は 2.6.0（2026-03-20） | CHANGELOG |
| LiteRT(.tflite) 直接インポート | **2.4 で追加** | CHANGELOG / whats-new |
| PyTorch(.pt2) 直接インポート | **2.5 で追加**（2026-01-23） | CHANGELOG / whats-new |
| 2.6 の PyTorch 関連変更 | `Buffer` のサポート追加、PyTorch インポートのメモリリーク修正 | CHANGELOG |
| 名前空間 | `Unity.InferenceEngine` | ソース |
| 主要API | `ModelLoader.Load(ModelAsset)` → `new Worker(model, BackendType)` → `worker.Schedule(inputs)` → `worker.PeekOutput()` → `DownloadToArray()` / `ReadbackAndClone()` | ドキュメント |
| Backend | `CPU`（Burst）、`GPUCompute`（Compute Shader。一部演算子は Windows で DirectML を利用）、`GPUPixel` | ドキュメント（create-an-engine.md） |

### 1.1 インポーターの構成（ソース）

| 形式 | Importer | ScriptedImporter version | 備考 |
|---|---|---|---|
| `.onnx` | `ONNXModelImporter` | — | `IDynamicDimImporter` を実装 → **動的次元をインポート時に固定値へ上書き可能** |
| `.pt2` | `TorchModelImporter` | 1 | `IDynamicDimImporter` **非実装**（動的次元の固定化 UI なし） |
| `.tflite` | `LiteRTModelImporter` | 2 | `IDynamicDimImporter` 非実装。`signatureKey` をシリアライズしてシグネチャ選択 |
| `.sentis` | `SentisModelImporter` | — | `IDynamicDimImporter` 実装 |

すべて `ModelImporterBase` を継承し、変換後の `Model` を `ModelWriter.SaveModel` で Sentis 形式にシリアライズして `ModelAsset` に格納する。
つまり **どの形式でも、ランタイムで読むのは Sentis 形式のモデル**（インポート時に変換・最適化済み）であり、Player にソース形式のパーサーは含まれない。

変換時の警告・エラーは `ModelConverterBase.ImportWarnings` に溜められ、`AssetImportContext.LogImportWarning/LogImportError` で出力される。

## 2. PyTorch Export（.pt2）

| 項目 | 内容 | 確認方法 |
|---|---|---|
| 想定 torch バージョン | `TorchModelConverter.m_SupportedTorchVersion = 2.9.1`。major/minor が異なると **警告のみ**（"Unexpected behavior may occur"） | ソース |
| ドキュメントのテスト環境 | Python 3 / PyTorch 2.9.1 / Transformers 4.48.0 | ドキュメント（export-convert-torch.md） |
| 読み込む内容 | `.pt2` の ZIP 内 `models/model.json`（ExportedProgram の JSON シリアライズ）、`data/weights/model_weights_config.json`、`data/constants/model_constants_config.json` | ソース |
| 対応 IR | Core ATen IR（約180演算子）。公式手順は `torch.export.export` → `run_decompositions(default_decompositions())` → int を int32 範囲へクランプ → `torch.export.save` | ドキュメント |
| 対応 dtype | float32/64/16、**bfloat16**、int8/16/32/64、uint8/16、bool（int 扱い）、float8(e4m3fn/e5m2) は型判定上 true | ドキュメント + ソース |
| 非対応 dtype | complex 系、量子化型（qint8 等）、uint32/64 | ドキュメント |
| 非対応機能 | 入力種別 `buffers`(※2.6で Buffer 対応追加とCHANGELOGにあるが unsupported features には残存)、`custom_obj`、`token`、named symbolic int/float 出力、forward 中の Python テンソル変更、`layout/device/pin_memory/non_blocking/memory_format` | ドキュメント |
| 演算子の注意 | `native_layer_norm` は `normalized_shape` の rank>1 非対応、`avg_pool2d` の `ceil_mode` 無視、`max_pool2d` の `dilation`/`ceil_mode` 無視、`adaptive_avg_pool` は窓サイズ均一のみ、`upsample` bicubic → linear 置換（警告）、`scatter_reduce` の mean 非対応、`index_put` の bool 複数要素非対応 | ドキュメント + ソース |
| 非対応演算子（明示） | `_cdist_forward`, `_embedding_bag`, `_fft_r2c`, `col2im`, `masked_scatter`, `_pdist_forward`, 各種 backward ほか | ドキュメント |

### torch.export の重要事項（PyTorch 公式）

- `torch.export.export(mod, args, dynamic_shapes=...)` は既定で non-strict モード（2.7 以降）。
- 動的 Shape は `torch.export.Dim("batch", min=..., max=...)` で宣言。
- `ExportedProgram.run_decompositions(torch.export.default_decompositions())` で Core ATen IR へ分解。
- `nn.LSTM` は Core ATen 演算子ではないため、分解によりセル演算（`addmm`/`sigmoid`/`tanh` 等）へ展開される。

## 3. LiteRT（.tflite）

| 項目 | 内容 | 確認方法 |
|---|---|---|
| サブグラフ | **最初のサブグラフのみ**使用（複数あると警告） | ドキュメント + ソース |
| シグネチャ | 対応。Inspector のドロップダウンで選択（`LiteRTModelImporter.signatureKey`）。未指定時は先頭シグネチャ | ドキュメント + ソース |
| レイアウト | LiteRT は NHWC、Sentis 内部は NCHW。変換時に `Transpose` を挿入（`PermutedFunctionalTensor` で遅延・相殺） | ドキュメント + ソース |
| 非対応 | 複数サブグラフ、`SIGN_BIT` 活性化、カスタム演算子、Sparse テンソル、StableHLO 全般、`while`/`if`、LSTM/RNN 系、`quantize` ほか | ドキュメント |
| 定数の非対応型 | `int4`、`bfloat16` | ドキュメント + ソース |
| FLOAT16 定数 | `ConstantTensor.FloatFromFloat16` で float32 へ展開（FP16 量子化モデルの重み） | ソース |
| `DEQUANTIZE` | 入力が float（＝FP16 重み）の場合のみ `Identity` として扱う。**int 入力は非対応** | ドキュメント + ソース |
| `QUANTIZE` | `WarnOpNotImplemented()`（非対応） | ソース |
| 量子化パラメータ | コンバータは `scale` / `zero_point` を参照していない。INT8/UINT8 定数は **生の整数値として Int テンソル**になる | ソース |

→ ソースから予想される挙動（**実測で確認する**）:

- FP16 量子化モデル: インポート・推論できる見込み（重みは float32 に展開されるので高速化はしない）。
- Dynamic Range Quantization: INT8 重みがスケールなしで Int テンソル化されるため、`FULLY_CONNECTED` / `CONV_2D` の型検証で失敗するか、誤った値になる可能性。
- Full INT8（Float 入出力）: 入口に `QUANTIZE` が入るため非対応演算子エラーの見込み。
- Full INT8（INT8 入出力）: `QUANTIZE` は入らないが、量子化演算を整数のまま扱えない可能性。

→ 実測（Editor, CPU。詳細は [`docs/litert/README.md`](litert/README.md)）:

| 予想 | 実測 |
|---|---|
| FP16 は動くが速くならない | 6 モデルすべてインポート・推論でき、インポート後のサイズは FP32 と同じ（float32 に展開）。予想どおり |
| DRQ は型検証で失敗 or 誤った値 | 変換後も INT8 テンソルを含まない（TFLiteConverter が量子化しなかった）`linear_relu` 以外は失敗。`FULLY_CONNECTED: ... not supported with type Int` でインポート失敗（mlp, mobilenet_v2, efficientnet_lite0）、またはインポートは通り推論時に `Conv.Execute` で NullReferenceException（cnn, mobilenet_v3_small） |
| Full INT8（float I/O）は `QUANTIZE` で失敗 | 全モデルで `Model contains unsupported operator(s): QUANTIZE`。予想どおり |
| Full INT8（int8 I/O）は扱えない可能性 | 全モデルでインポート失敗（`FULLY_CONNECTED ... type Int`、MobileNetV3 は `MUL` 変換中の NullReferenceException） |

## 4. ONNX インポートとの違い（ソース・ドキュメント）

| 観点 | ONNX | PyTorch (.pt2) | LiteRT (.tflite) |
|---|---|---|---|
| 変換経路 | PyTorch → `torch.onnx.export` → ONNX | PyTorch → `torch.export` → Core ATen → `.pt2` | TF/Keras → `TFLiteConverter` → `.tflite` |
| 演算子集合 | ONNX opset（2.6 で opset 25 まで公式対応） | Core ATen IR | TFLite builtin ops |
| 動的次元の固定化 | Importer 設定で可能 | 不可（export 時に静的にするか、`Dim` で宣言） | 不可（`shape_signature` に依存） |
| 外部重み | 同一ディレクトリの外部データを自動読込 | `.pt2` 内に内包 | `.tflite` 内に内包 |
| メタデータコールバック | `IONNXMetadataImportCallbackReceiver` | なし | なし |
| 量子化 | ONNX の QDQ 等（本検証対象外） | 量子化型は非対応 | FP16 のみ実用見込み（上記） |

## 5. CPU / GPUCompute

- 対応表の dtype 列で `float*`/`int*` は「DirectML でアクセラレーションされる演算子」（`MatMul`, `Conv`, `Reduce*` 等）。
- `GPUPixel` は `TopK`/`sort`/`randperm` 非対応。本検証では CPU と GPUCompute を対象とする。

## 6. Unity CLI による自動テスト・ベンチマーク

| 用途 | コマンド |
|---|---|
| EditMode テスト | `Unity.exe -batchmode -projectPath UnityProject -runTests -testPlatform EditMode -testResults results/editmode.xml -logFile -` |
| PlayMode テスト | `-testPlatform PlayMode`（`-nographics` を付けると GPUCompute が使えないため付けない） |
| 任意処理 | `-batchmode -executeMethod Namespace.Class.Method -quit` |
| Player ビルド | `BuildPipeline.BuildPlayer` を `-executeMethod` から呼ぶ |
| Graphics API 指定 | Editor: `-force-d3d12`、Player: `PlayerSettings.SetGraphicsAPIs(StandaloneWindows64, [Direct3D12])` |

Test Framework は Unity 6.7 に `com.unity.test-framework@1.9.0` が組み込みパッケージとして同梱。

## 7. Python 環境の決定

| パッケージ | 採用バージョン | 理由 |
|---|---|---|
| Python | 3.14（uv 管理） | 使用する全パッケージが cp314 の Windows/Linux wheel を提供していることを確認 |
| torch / torchvision | 2.9.1 / 0.24.1 | Sentis 2.6.1 の想定バージョン（ソース・ドキュメント）。最新 2.15 は互換性検証として別途扱う |
| tensorflow | 2.22.0 | 最新安定版。`tf.lite.TFLiteConverter` を使用 |
| ai-edge-litert | 2.4.1 | LiteRT ネイティブランタイム（Interpreter）。Windows wheel あり |
| onnx / onnxruntime | 1.23.2 / 1.32.0 | ONNX 比較用 |
| tf2onnx | 1.17.0 | Keras → ONNX（同一重みで比較） |
| onnxscript | 0.7.2 | `torch.onnx.export(dynamo=True)` に必要 |

## 参考リンク

- Sentis 2.6 マニュアル: https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/index.html
- Supported PyTorch operators: https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/supported-torch-export-operators.html
- Supported LiteRT operators: https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/supported-litert-operators.html
- torch.export: https://docs.pytorch.org/docs/stable/export.html
- Core ATen IR: https://docs.pytorch.org/docs/stable/torch.compiler_ir.html#core-aten-ir
- LiteRT: https://ai.google.dev/edge/litert
- LiteRT 量子化: https://ai.google.dev/edge/litert/models/model_optimization
- TFLite 'tfl' dialect: https://www.tensorflow.org/mlir/tfl_ops
