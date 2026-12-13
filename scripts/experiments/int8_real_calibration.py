"""LiteRT INT8 (int8_float_io): calibration on noise (litert.generate) vs on real images, Top-1 on the eval set.

Calibration uses 10 Imagenette *train* images per class (seed 7); evaluation uses the val images of
``common.realimages`` (no overlap). Both models run on the LiteRT builtin kernels without the default XNNPACK delegate,
because XNNPACK fails to prepare the real-calibrated MobileNetV3 ("failed to create XNNPACK runtime").

    uv run python scripts/experiments/int8_real_calibration.py      # after litert.generate and common.realimages
"""

from __future__ import annotations

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from PIL import Image

from common import paths
from common import realimages as ri
from litert import convert, models


def top1(path, x: np.ndarray) -> np.ndarray:
    it = Interpreter(
        model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    )
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    pred = []
    for i in range(len(x)):
        it.set_tensor(inp["index"], x[i : i + 1])
        it.invoke()
        pred.append(int(it.get_tensor(out["index"]).argmax()))
    return np.array(pred)


def main() -> int:
    train = ri.download().parent / "train"
    calib = np.stack([ri.preprocess_keras(Image.open(p)) for p, _ in ri.select_images(train, 10, seed=7)])
    x = np.load(paths.DATA_ROOT / "realimages" / "imagenette_nhwc.npy")
    labels = np.load(paths.DATA_ROOT / "realimages" / "labels.npy")
    out_dir = paths.RESULTS / "tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    convert.representative_dataset = lambda spec, n=100: lambda: ([calib[i : i + 1]] for i in range(len(calib)))
    for name in ("mobilenet_v2", "mobilenet_v3_small"):
        spec = models.ZOO[name]
        real = out_dir / f"{name}_int8_realcalib.tflite"
        real.write_bytes(convert.convert(spec.build(), spec, "int8_float_io").content)
        noise = paths.MODELS_ROOT / "litert" / name / "int8_float_io.tflite"
        for tag, path in (("noise calibration", noise), ("real-image calibration", real)):
            print(f"{name:20s} {tag:24s} top1_acc={(top1(path, x) == labels).mean():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
