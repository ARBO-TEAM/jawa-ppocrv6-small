#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
ONNX_VENV_DIR = ROOT / ".venv-onnx"
DEFAULT_PADDLE_INDEX_URL = "https://www.paddlepaddle.org.cn/packages/stable/cu129/"


def _python_in(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def venv_python() -> Path:
    return _python_in(VENV_DIR)


def run_cmd(cmd: list, cwd: Path = ROOT, env: dict | None = None):
    print(f"\n>>> {' '.join(str(c) for c in cmd)}")
    subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=env, check=True)


def _has_paddle(py: Path) -> bool:
    result = subprocess.run(
        [str(py), "-c", "import paddle"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def ensure_venv(install_deps: bool = True, paddle_index_url: str | None = None) -> Path:
    py = venv_python()
    uv = shutil.which("uv")
    if not py.exists():
        print(f"[ENV] Creating isolated .venv at {VENV_DIR} ...")
        if uv:
            run_cmd([uv, "venv", "--python", sys.executable, str(VENV_DIR)])
        else:
            run_cmd([sys.executable, "-m", "venv", str(VENV_DIR)])
    elif uv:
        ver_check = subprocess.run(
            [str(py), "-c", "import sys; raise SystemExit(0 if sys.version_info < (3, 13) else 1)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if ver_check.returncode != 0:
            print("[ENV] Recreating .venv with Python < 3.13 for paddle2onnx/paddle compatibility ...")
            run_cmd([uv, "venv", "--clear", "--python", sys.executable, str(VENV_DIR)])
    if install_deps:
        req = ROOT / "requirements.txt"
        if uv:
            run_cmd([uv, "pip", "install", "--python", str(py), "-r", str(req)])
        else:
            run_cmd([py, "-m", "pip", "install", "-q", "-r", str(req)])

        if not _has_paddle(py):
            index_url = (
                paddle_index_url
                or os.environ.get("PADDLE_INDEX_URL")
                or DEFAULT_PADDLE_INDEX_URL
            )
            print(f"[ENV] Installing paddlepaddle-gpu from {index_url} ...")
            if uv:
                run_cmd([
                    uv, "pip", "install", "--python", str(py),
                    "paddlepaddle-gpu",
                    "--index-url", index_url,
                    "--extra-index-url", "https://pypi.org/simple",
                    "--index-strategy", "unsafe-best-match",
                ])
            else:
                run_cmd([
                    py, "-m", "pip", "install",
                    "paddlepaddle-gpu",
                    "-i", index_url,
                    "--extra-index-url", "https://pypi.org/simple",
                ])
    return py


def resolve_paddleocr(cli_arg: str | None, auto_clone: bool = True) -> Path:
    candidates = [
        cli_arg,
        os.environ.get("PADDLEOCR_DIR"),
        str(ROOT / "PaddleOCR"),
        str(ROOT.parent / "PaddleOCR"),
    ]
    for c in candidates:
        if c and (Path(c) / "tools" / "train.py").exists():
            return Path(c).resolve()
    if auto_clone:
        target = ROOT / "PaddleOCR"
        print(f"[GIT] PaddleOCR not found locally. Shallow-cloning into {target} ...")
        run_cmd([
            "git", "clone", "--depth", "1",
            "https://github.com/PaddlePaddle/PaddleOCR.git",
            str(target),
        ])
        return target.resolve()
    raise FileNotFoundError(
        "PaddleOCR directory not found! Pass --paddleocr-dir /path/to/PaddleOCR "
        "or allow auto-clone."
    )


def _resolve_checkpoint(ckpt: str) -> str:
    base = ckpt[:-9] if ckpt.endswith(".pdparams") else ckpt
    base_path = Path(base)
    resolved = base_path if base_path.is_absolute() else (ROOT / base_path)
    if Path(f"{resolved}.pdparams").exists():
        return base

    if base_path.name == "best_accuracy":
        fallback = ROOT / "output" / "jawa_ppocrv6_small" / "latest"
        if Path(f"{fallback}.pdparams").exists():
            print(f"[WARN] {resolved}.pdparams not found; falling back to {fallback}")
            return "./output/jawa_ppocrv6_small/latest"

    raise FileNotFoundError(
        f"Checkpoint not found: {resolved}.pdparams"
    )


def _has_export_stack(py: Path) -> bool:
    result = subprocess.run(
        [str(py), "-c", "import paddle2onnx.command, yaml, cv2, requests"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def ensure_onnx_python(main_py: Path) -> tuple[Path, bool]:
    if _has_export_stack(main_py):
        return main_py, True
    onnx_py = _python_in(ONNX_VENV_DIR)
    if not onnx_py.exists() or not _has_export_stack(onnx_py):
        uv = shutil.which("uv")
        print(f"[ENV] Setting up isolated CPU paddle2onnx environment at {ONNX_VENV_DIR} ...")
        if not onnx_py.exists():
            if uv:
                run_cmd([uv, "venv", "--python", sys.executable, str(ONNX_VENV_DIR)])
            else:
                run_cmd([sys.executable, "-m", "venv", str(ONNX_VENV_DIR)])
        pkgs = [
            "setuptools>=69.0.0",
            "packaging>=24.0",
            "paddlepaddle==3.1.1",
            "paddle2onnx==2.0.2rc3",
            "pyyaml>=6.0.1",
            "tqdm>=4.66.0",
            "opencv-python-headless>=4.9.0",
            "rapidfuzz>=3.0.0",
            "lmdb>=1.4.0",
            "pyclipper>=1.3.0",
            "shapely>=2.0.0",
            "scikit-image>=0.22.0",
            "scipy>=1.11.0",
            "lxml>=5.0.0",
            "beautifulsoup4>=4.12.0",
            "attrdict3>=2.0.2",
            "albumentations>=1.4.0",
            "requests>=2.31.0",
        ]
        if uv:
            run_cmd([uv, "pip", "install", "--python", str(onnx_py), *pkgs])
        else:
            run_cmd([onnx_py, "-m", "pip", "install", "-q", *pkgs])
    return onnx_py, False


def _detect_exported_model_filename(inference_dir: Path) -> str:
    for candidate in ("inference.json", "inference.pdmodel"):
        if (inference_dir / candidate).exists():
            return candidate
    raise FileNotFoundError(
        f"No exported Paddle model found in {inference_dir} "
        "(expected inference.json or inference.pdmodel)."
    )


def cmd_setup(args):
    py = ensure_venv(
        install_deps=not getattr(args, "skip_install", False),
        paddle_index_url=getattr(args, "paddle_index_url", None),
    )
    run_cmd([py, ROOT / "scripts" / "00_preflight.py"])
    run_cmd([py, ROOT / "scripts" / "01_setup_assets.py"])
    run_cmd([py, ROOT / "scripts" / "02_prepare_real_data.py"])
    print("\n[DONE] Setup complete. Inspect output/font_check.png if running step-by-step.")


def cmd_prep(args):
    py = ensure_venv(install_deps=False)
    if not getattr(args, "skip_surgery", False):
        surgery_cmd = [py, ROOT / "scripts" / "03_build_dict_and_surgery.py"]
        if getattr(args, "src", None):
            surgery_cmd += ["--src", args.src]
        if getattr(args, "hf_repo", None):
            surgery_cmd += ["--hf-repo", args.hf_repo]
        run_cmd(surgery_cmd)

    synth_cmd = [
        py,
        ROOT / "scripts" / "04_generate_synth.py",
        "--num-samples",
        str(getattr(args, "num_samples", 10000)),
        "--workers",
        str(getattr(args, "workers", 4)),
    ]
    if getattr(args, "text_file", None):
        synth_cmd += ["--text-file", args.text_file]
    if getattr(args, "fresh", False):
        synth_cmd += ["--fresh"]
    run_cmd(synth_cmd)
    print("\n[DONE] Data & init weights ready.")


def cmd_train(args):
    py = ensure_venv(install_deps=False)
    pocr = resolve_paddleocr(getattr(args, "paddleocr_dir", None), auto_clone=True)
    cmd = [
        py,
        pocr / "tools" / "train.py",
        "-c",
        ROOT / "configs" / "rec_jawa_ppocrv6_small.yml",
    ]
    overrides = []
    if getattr(args, "epochs", None) is not None:
        overrides.append(f"Global.epoch_num={args.epochs}")
    if getattr(args, "resume", None):
        overrides.append(f"Global.checkpoints={args.resume}")
    if overrides:
        cmd += ["-o"] + overrides

    env = os.environ.copy()
    env.setdefault("FLAGS_enable_pir_api", "1")
    run_cmd(cmd, env=env)


def cmd_export(args):
    py = ensure_venv(install_deps=False)
    pocr = resolve_paddleocr(getattr(args, "paddleocr_dir", None), auto_clone=True)
    onnx_dir = ROOT / "output" / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = onnx_dir / "jawa_ppocrv6_small.onnx"
    ckpt = _resolve_checkpoint(
        getattr(args, "checkpoint", "./output/jawa_ppocrv6_small/best_accuracy")
    )
    inference_dir = ROOT / "output" / "inference"

    export_py, export_uses_gpu = ensure_onnx_python(py)
    export_overrides = [
        f"Global.pretrained_model={ckpt}",
        f"Global.save_inference_dir={inference_dir}",
    ]
    if not export_uses_gpu:
        export_overrides.append("Global.use_gpu=false")

    env = os.environ.copy()
    env.setdefault("FLAGS_enable_pir_api", "1")
    run_cmd([
        export_py,
        pocr / "tools" / "export_model.py",
        "-c",
        ROOT / "configs" / "rec_jawa_ppocrv6_small.yml",
        "-o",
        *export_overrides,
    ], env=env)

    model_filename = _detect_exported_model_filename(inference_dir)
    run_cmd([
        export_py,
        "-m",
        "paddle2onnx.command",
        "--model_dir",
        inference_dir,
        "--model_filename",
        model_filename,
        "--params_filename",
        "inference.pdiparams",
        "--save_file",
        fp32_onnx,
        "--opset_version",
        "14",
        "--enable_auto_update_opset",
        "True",
        "--enable_onnx_checker",
        "True",
        "--optimize_tool",
        "None",
    ])
    run_cmd([py, ROOT / "scripts" / "05_export_and_smoke_test.py"])


def cmd_all(args):
    print("=== Running FULL ONE-SHOT Pipeline (setup -> prep -> train -> export) ===")
    cmd_setup(args)
    cmd_prep(args)
    cmd_train(args)
    cmd_export(args)
    print("\n[ALL DONE] Release artifacts ready in output/onnx/!")


def main():
    parser = argparse.ArgumentParser(description="Jawa-PP-OCRv6-Small All-in-One Runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Create .venv, preflight, download fonts & real data")
    p_setup.add_argument("--skip-install", action="store_true")
    p_setup.add_argument(
        "--paddle-index-url",
        type=str,
        default=None,
        help=f"Index URL for paddlepaddle-gpu (default: PADDLE_INDEX_URL or {DEFAULT_PADDLE_INDEX_URL})",
    )
    p_setup.set_defaults(func=cmd_setup)

    p_prep = sub.add_parser("prep", help="Weight surgery + parallel synthetic data generation")
    p_prep.add_argument("--src", type=str, default=None, help="Local pretrained .pdparams path")
    p_prep.add_argument("--hf-repo", type=str, default="medyas/arabic_PP-OCRv6_small_rec", help="Fallback HF repo to fetch .pdparams")
    p_prep.add_argument("--skip-surgery", action="store_true")
    p_prep.add_argument("--num-samples", type=int, default=10000)
    p_prep.add_argument("--workers", type=int, default=4)
    p_prep.add_argument("--text-file", type=str, default=None)
    p_prep.add_argument("--fresh", action="store_true")
    p_prep.set_defaults(func=cmd_prep)

    p_train = sub.add_parser("train", help="Run AMP FP16 PaddleOCR training")
    p_train.add_argument("--paddleocr-dir", type=str, default=None)
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--resume", type=str, default=None)
    p_train.set_defaults(func=cmd_train)

    p_exp = sub.add_parser("export", help="Export Paddle -> ONNX FP32 -> INT8 + smoke test")
    p_exp.add_argument("--paddleocr-dir", type=str, default=None)
    p_exp.add_argument("--checkpoint", type=str, default="./output/jawa_ppocrv6_small/best_accuracy")
    p_exp.set_defaults(func=cmd_export)

    p_all = sub.add_parser("all", help="Run entire pipeline end-to-end in one shot")
    p_all.add_argument("--skip-install", action="store_true")
    p_all.add_argument(
        "--paddle-index-url",
        type=str,
        default=None,
        help=f"Index URL for paddlepaddle-gpu (default: PADDLE_INDEX_URL or {DEFAULT_PADDLE_INDEX_URL})",
    )
    p_all.add_argument("--src", type=str, default=None)
    p_all.add_argument("--hf-repo", type=str, default="medyas/arabic_PP-OCRv6_small_rec")
    p_all.add_argument("--skip-surgery", action="store_true")
    p_all.add_argument("--num-samples", type=int, default=10000)
    p_all.add_argument("--workers", type=int, default=4)
    p_all.add_argument("--text-file", type=str, default=None)
    p_all.add_argument("--fresh", action="store_true")
    p_all.add_argument("--paddleocr-dir", type=str, default=None)
    p_all.add_argument("--epochs", type=int, default=None)
    p_all.add_argument("--resume", type=str, default=None)
    p_all.add_argument("--checkpoint", type=str, default="./output/jawa_ppocrv6_small/best_accuracy")
    p_all.set_defaults(func=cmd_all)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
