import argparse
import contextlib
import importlib.util
import inspect
import io
import os
import random
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from tqdm import tqdm

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from text_renderer import LineRenderSpec, ShapingRenderer, render_line

ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"
SYNTH_DIR = ROOT / "data" / "synth"
MANIFEST_PATH = ROOT / "data" / "synth_manifest.tsv"
DICT_PATH = ROOT / "data" / "dict" / "jawa_dict.txt"
SYNTH_DIR.mkdir(parents=True, exist_ok=True)

_WORKER_FONT_PATHS: list[str] = []
_WORKER_RENDERER: ShapingRenderer | None = None
_WORKER_AUG = None

TRANSLITERATOR_CANDIDATES = (
    "dotransliterate",
    "translatethis",
    "latin_to_javanese",
    "convert",
    "to_javanese",
    "transliterate",
)


def _make_affine():
    params = inspect.signature(A.Affine.__init__).parameters
    fill_kwarg = {"fill": (245, 242, 235)} if "fill" in params else {"cval": (245, 242, 235)}
    return A.Affine(rotate=(-2.0, 2.0), shear=(-2.0, 2.0), p=0.5, **fill_kwarg)


def _init_worker(font_paths: list[str]):
    global _WORKER_FONT_PATHS, _WORKER_RENDERER, _WORKER_AUG
    _WORKER_FONT_PATHS = font_paths
    _WORKER_RENDERER = ShapingRenderer()
    _WORKER_AUG = A.Compose([
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=0.5),
            A.MotionBlur(blur_limit=3, p=0.3),
        ], p=0.4),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        _make_affine(),
        A.ImageCompression(quality_range=(60, 92), p=0.4),
    ])


def _render_task(task):
    idx, text, seed = task
    rng = random.Random(seed)
    font_path = rng.choice(_WORKER_FONT_PATHS)
    font_size = rng.choice((24, 28, 32, 36))

    pad_x = rng.randint(10, 18)
    pad_y = rng.randint(14, 20)
    bg_val = rng.randint(232, 255)
    bg_color = (bg_val, bg_val - rng.randint(0, 8), bg_val - rng.randint(0, 14))
    ink_val = rng.randint(10, 55)

    spec = LineRenderSpec(
        text=text,
        font_path=font_path,
        font_size=font_size,
        bg_color=bg_color,
        ink_color=(ink_val, ink_val, ink_val),
        pad_x=pad_x,
        pad_y=pad_y,
    )
    img = render_line(spec, renderer=_WORKER_RENDERER)

    arr = _WORKER_AUG(image=np.array(img))["image"]
    out_path = SYNTH_DIR / f"synth_{idx:06d}.jpg"
    cv2.imwrite(str(out_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return f"{out_path.relative_to(ROOT).as_posix()}\t{text}"


def _accepts_single_positional(fn) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False

    required_positional = 0
    total_positional = 0
    has_var_positional = False
    for param in sig.parameters.values():
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            total_positional += 1
            if param.default is inspect.Parameter.empty:
                required_positional += 1
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_var_positional = True
        elif param.kind == inspect.Parameter.KEYWORD_ONLY and param.default is inspect.Parameter.empty:
            return False

    return required_positional <= 1 and (total_positional >= 1 or has_var_positional)


def _contains_javanese(text: str) -> bool:
    return any(0xA980 <= ord(ch) <= 0xA9DF for ch in text)


def load_transliterator():
    repo_dir = ROOT / "tools" / "latintojavanese"
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    modules = []
    for py_file in sorted(repo_dir.rglob("*.py")):
        if py_file.name.startswith("test"):
            continue
        parent_str = str(py_file.parent)
        if parent_str not in sys.path:
            sys.path.insert(0, parent_str)
        spec = importlib.util.spec_from_file_location(py_file.stem, py_file)
        if not spec or not spec.loader:
            continue
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:
            continue
        modules.append((py_file.name, mod))

    for fn_name in TRANSLITERATOR_CANDIDATES:
        for file_name, mod in modules:
            fn = getattr(mod, fn_name, None)
            if not callable(fn) or not _accepts_single_positional(fn):
                continue
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    sample = str(fn("hanacaraka"))
            except Exception:
                continue
            if _contains_javanese(sample):
                print(f"[OK] Loaded transliterator `{fn_name}` from {file_name}")
                return fn

    raise ImportError(f"No valid single-argument Javanese transliterator found in {repo_dir}.")


def iter_text_source(text_file: str | None):
    if text_file:
        with open(text_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line.strip()
    else:
        from datasets import load_dataset

        ds = load_dataset("wikimedia/wikipedia", "20231101.jv", split="train", streaming=True)
        for row in ds:
            yield row["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--real-oversample", type=int, default=5)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--text-file", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    to_javanese = load_transliterator()
    valid_chars = set(DICT_PATH.read_text(encoding="utf-8").splitlines()) | {" "}
    font_paths = [str(p) for p in sorted(FONTS_DIR.glob("*.ttf"))]
    assert font_paths, "No .ttf fonts found in fonts/!"

    existing = []
    if MANIFEST_PATH.exists():
        existing = [l for l in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[RESUME] Found {len(existing)} existing synthetic lines.")

    needed = max(0, args.num_samples - len(existing))
    if needed > 0:
        rng = random.Random(args.seed + len(existing))
        tasks = []
        start_idx = len(existing)
        print(f"[TEXT] Collecting & transliterating {needed} clean Javanese lines ...")
        for doc in iter_text_source(args.text_file):
            words = doc.replace("\n", " ").split()
            i = 0
            while i < len(words) and len(tasks) < needed:
                chunk_len = rng.randint(4, 9)
                latin = " ".join(words[i : i + chunk_len])
                i += chunk_len
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        jv = unicodedata.normalize("NFC", str(to_javanese(latin)).strip())
                except Exception:
                    continue
                if not jv or len(jv) > 75 or any(ch not in valid_chars for ch in jv):
                    continue
                idx = start_idx + len(tasks)
                tasks.append((idx, jv, args.seed + idx))
            if len(tasks) >= needed:
                break

        print(f"[RENDER] Parallel rendering {len(tasks)} lines with {args.workers} workers ...")
        with open(MANIFEST_PATH, "a", encoding="utf-8") as mf:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(font_paths,),
            ) as ex:
                for entry in tqdm(ex.map(_render_task, tasks, chunksize=32), total=len(tasks), desc="Rendering"):
                    existing.append(entry)
                    mf.write(entry + "\n")

    combined = list(existing[: args.num_samples])
    real_train_path = ROOT / "data" / "real_train_list.txt"
    if real_train_path.exists():
        real_lines = [l for l in real_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        combined.extend(real_lines * args.real_oversample)

    random.Random(args.seed).shuffle(combined)
    train_list_path = ROOT / "data" / "train_list.txt"
    train_list_path.write_text("\n".join(combined) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {len(combined)} total lines -> {train_list_path}")


if __name__ == "__main__":
    main()
