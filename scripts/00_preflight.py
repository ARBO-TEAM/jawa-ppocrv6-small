import shutil
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

ROOT = Path(__file__).resolve().parent.parent


def main():
    errors, warnings = [], []
    print("=== Local Preflight Safety Check ===")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")

    in_venv = (sys.prefix != sys.base_prefix) or ("conda" in sys.prefix.lower())
    if in_venv:
        print("[OK] Isolated virtualenv/conda active.")
    else:
        warnings.append("Not inside a virtualenv! Use `python run.py setup`.")

    free_gb = shutil.disk_usage(ROOT).free / (1024 ** 3)
    if free_gb >= 5.0:
        print(f"[OK] Free disk space: {free_gb:.1f} GB")
    else:
        errors.append(f"Low disk space: {free_gb:.1f} GB free (need >= 5.0 GB).")

    try:
        from text_renderer import detect_shaping_backend

        backend = detect_shaping_backend()
        print(f"[OK] Complex-script shaping backend: {backend}")
    except (ImportError, RuntimeError) as exc:
        errors.append(str(exc))

    try:
        import paddle

        cuda_compiled = paddle.device.is_compiled_with_cuda()
        gpu_count = paddle.device.cuda.device_count() if cuda_compiled else 0
        if cuda_compiled and gpu_count > 0:
            gpu_name = paddle.device.cuda.get_device_name(0)
            print(f"[OK] PaddlePaddle {paddle.__version__} | CUDA: available | GPU: {gpu_name}")
        else:
            warnings.append(
                f"PaddlePaddle {paddle.__version__} | CUDA: unavailable (gpu_count={gpu_count})."
            )
    except ImportError:
        warnings.append("PaddlePaddle not installed in .venv yet (install paddlepaddle-gpu for training).")

    try:
        import onnxruntime as ort

        print(f"[OK] ONNX Runtime {ort.__version__}")
    except ImportError:
        warnings.append("onnxruntime not installed yet.")

    for w in warnings:
        print(f"[WARN] {w}")
    for e in errors:
        print(f"[FAIL] {e}")

    if errors:
        sys.exit(1)
    print("[OK] Preflight PASSED.")


if __name__ == "__main__":
    main()
