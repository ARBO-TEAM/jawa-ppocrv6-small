import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent.parent
FP32_ONNX = ROOT / "output" / "onnx" / "jawa_ppocrv6_small.onnx"
INT8_ONNX = ROOT / "output" / "onnx" / "jawa_ppocrv6_small_int8.onnx"
DICT_PATH = ROOT / "data" / "dict" / "jawa_dict.txt"
VAL_LIST = ROOT / "data" / "val_list.txt"


def preprocess(
    img_path: Path,
    target_h: int = 48,
    max_w: int = 1024,
    min_w: int = 32,
    x_scale: float = 1.35,
) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")
    h, w = img.shape[:2]
    scaled_max_w = max(min_w, int(np.ceil(max_w * max(1.0, x_scale) / 8.0) * 8))
    resized_w = max(1, min(scaled_max_w, int(np.ceil(target_h * x_scale * (w / float(h))))))
    padded_w = max(min_w, ((resized_w + 7) // 8) * 8)
    resized = (cv2.resize(img, (resized_w, target_h)).astype(np.float32) / 255.0 - 0.5) / 0.5
    padded = np.zeros((target_h, padded_w, 3), dtype=np.float32)
    padded[:, :resized_w, :] = resized
    return np.transpose(padded, (2, 0, 1))[None, ...]


def ctc_decode(preds: np.ndarray, charset: list[str]) -> str:
    idxs = preds.argmax(axis=2)[0]
    chars, prev = [], -1
    for i in idxs:
        if i != 0 and i != prev and i < len(charset):
            chars.append(charset[i])
        prev = i
    return "".join(chars)


def evaluate_model(model_path: Path, lines: list[list[str]], charset: list[str], print_samples: int = 0):
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    latencies = []
    exact_matches = 0
    norm_sims = []

    for idx, (rel_path, gt) in enumerate(lines):
        x = preprocess(ROOT / rel_path)
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: x})[0]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        pred = ctc_decode(out, charset)

        if pred == gt:
            exact_matches += 1
        norm_sims.append(Levenshtein.normalized_similarity(pred, gt))

        if idx < print_samples:
            print(f"[{idx + 1}] GT  : {gt}\n[{idx + 1}] PRED: {pred}\n")

    total = len(lines)
    return {
        "size_mb": model_path.stat().st_size / 1e6,
        "latency_ms": float(np.mean(latencies)),
        "exact": exact_matches,
        "total": total,
        "exact_acc": exact_matches / total,
        "norm_ed": float(np.mean(norm_sims)),
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assert FP32_ONNX.exists(), f"Missing {FP32_ONNX}"
    ort.set_default_logger_severity(3)
    quantize_dynamic(str(FP32_ONNX), str(INT8_ONNX), weight_type=QuantType.QUInt8)
    fp32_mb = FP32_ONNX.stat().st_size / 1e6
    int8_mb = INT8_ONNX.stat().st_size / 1e6
    print(f"[OK] FP32: {fp32_mb:.2f} MB | INT8: {int8_mb:.2f} MB")

    charset = ["<blank>"] + DICT_PATH.read_text(encoding="utf-8").splitlines() + [" "]
    lines = [
        line.split("\t", 1)
        for line in VAL_LIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and "\t" in line
    ]
    if not lines:
        raise RuntimeError(f"No validation entries found in {VAL_LIST}")

    fp32_stats = evaluate_model(FP32_ONNX, lines, charset, print_samples=10)
    int8_stats = evaluate_model(INT8_ONNX, lines, charset, print_samples=0)

    for label, stats in (("FP32", fp32_stats), ("INT8", int8_stats)):
        print(
            f"[OK] {label}: size={stats['size_mb']:.2f} MB | "
            f"latency={stats['latency_ms']:.2f} ms/line | "
            f"exact={stats['exact']}/{stats['total']} ({stats['exact_acc'] * 100:.2f}%) | "
            f"norm_edit_dis={stats['norm_ed']:.4f}"
        )


if __name__ == "__main__":
    main()
