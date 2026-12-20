import argparse
import contextlib
import importlib.util
import inspect
import io
import os
import random
import re
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import albumentations as A
import cv2
import freetype
import numpy as np
from tqdm import tqdm

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from text_renderer import LineRenderSpec, ShapingRenderer, render_line

ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"
EXTRA_FONTS_DIR = FONTS_DIR / "extra"
HELDOUT_FONTS_DIR = ROOT / "output" / "real_world_test" / "heldout_fonts"
SYNTH_DIR = ROOT / "data" / "synth"
VAL_V2_DIR = ROOT / "data" / "val_v2"
MANIFEST_PATH = ROOT / "data" / "synth_manifest.tsv"
WIKISOURCE_PATH = ROOT / "data" / "wikisource_jawa.txt"
DICT_PATH = ROOT / "data" / "dict" / "jawa_dict.txt"
VAL_LIST_PATH = ROOT / "data" / "val_list.txt"
WIKISOURCE_HELDOUT_TAIL = 200
DOUBLE_CECAK_RE = re.compile(r"\uA981+")


class VisualDomain(Enum):
    CLEAN_PDF = "clean_pdf"
    CALLIGRAPHIC_SLANT = "calligraphic_slant"
    OUTDOOR_SIGN = "outdoor_sign"
    SCANNED_DOC = "scanned_doc"


DOMAIN_WEIGHTS: dict[VisualDomain, float] = {
    VisualDomain.CLEAN_PDF: 0.40,
    VisualDomain.CALLIGRAPHIC_SLANT: 0.25,
    VisualDomain.OUTDOOR_SIGN: 0.20,
    VisualDomain.SCANNED_DOC: 0.15,
}

VAL_DOMAIN_WEIGHTS: dict[VisualDomain, float] = {
    VisualDomain.CLEAN_PDF: 0.30,
    VisualDomain.CALLIGRAPHIC_SLANT: 0.25,
    VisualDomain.OUTDOOR_SIGN: 0.25,
    VisualDomain.SCANNED_DOC: 0.20,
}

DARK_SIGN_PALETTES = (
    ((12, 55), (70, 130), (35, 85)),
    ((20, 50), (40, 85), (85, 140)),
    ((120, 185), (25, 55), (25, 55)),
    ((20, 55), (20, 55), (25, 55)),
)

TRANSLITERATOR_CANDIDATES = (
    "dotransliterate",
    "translatethis",
    "latin_to_javanese",
    "convert",
    "to_javanese",
    "transliterate",
)

_NGLEGENA = tuple("ꦏꦒꦔꦕꦗꦚꦛꦝꦠꦢꦤꦥꦧꦩꦪꦫꦭꦮꦱꦲ")
_REKAN_BASES = tuple("ꦏꦢꦥꦗꦒꦲꦱ")
_DIGITS = tuple("꧐꧑꧒꧓꧔꧕꧖꧗꧘꧙")
_COMBINING_VOWELS = frozenset("\uA9B4\uA9B5\uA9B6\uA9B7\uA9B8\uA9B9\uA9BA\uA9BB\uA9BC")
_COMBINING_MEDIALS = frozenset("\uA9BD\uA9BE\uA9BF")
_COMBINING_FINALS = frozenset("\uA980\uA981\uA982\uA983")
_PADA_CHARS = frozenset("\uA9C1\uA9C2\uA9C3\uA9C4\uA9C5\uA9C6\uA9C7\uA9C8\uA9C9\uA9CA\uA9CB\uA9CC\uA9CD\uA9CF")
_SWARA_AND_VOCALIC = frozenset("\uA984\uA985\uA986\uA987\uA988\uA989\uA98A\uA98B\uA98C\uA98D\uA98E")

_SWARA_EXAMPLES: dict[str, tuple[str, ...]] = {
    "\uA984": ("ꦄꦔꦶꦤ꧀", "ꦄꦒꦩ", "ꦄꦏ꧀ꦱꦫ"),
    "\uA985": ("ꦅꦤ꧀ꦢꦿ", "ꦅꦱ꧀ꦮꦫ"),
    "\uA986": ("ꦆꦤ꧀ꦢꦺꦴꦤꦺꦱꦶꦪ", "ꦆꦭ꧀ꦩꦸ", "ꦆꦧꦸ"),
    "\uA987": ("ꦇꦱ꧀ꦮꦫ", "ꦇꦤ꧀ꦢꦿ"),
    "\uA988": ("ꦈꦠꦫ", "ꦈꦩꦸꦂ", "ꦈꦭꦩ"),
    "\uA989": ("ꦉꦒ", "ꦉꦱꦶꦏ꧀", "ꦉꦩ꧀ꦧꦸꦭꦤ꧀"),
    "\uA98A": ("ꦊꦩꦃ", "ꦊꦒꦶ", "ꦊꦱ꧀ꦠꦫꦶ"),
    "\uA98B": ("ꦋꦩꦃ", "ꦋꦒꦶ"),
    "\uA98C": ("ꦌꦫꦺꦴꦥ", "ꦌꦏꦺꦴꦤꦺꦴꦩꦶ"),
    "\uA98D": ("ꦍꦫꦮꦠ", "ꦍꦱ꧀ꦮꦂꦪ"),
    "\uA98E": ("ꦎꦏ꧀ꦠꦺꦴꦧꦼꦂ", "ꦎꦭꦃꦫꦒ"),
}

_FALLBACK_WORDS = (
    "ꦥꦼꦩꦼꦫꦶꦤ꧀ꦠꦃ",
    "ꦏꦧꦸꦥꦠꦺꦤ꧀",
    "ꦱꦸꦫꦏꦂꦠ",
    "ꦔꦪꦺꦴꦒꦾꦏꦂꦠ",
    "ꦗꦮꦠꦼꦔꦃ",
    "ꦤꦸꦱꦤ꧀ꦠꦫ",
    "ꦥꦿꦗ",
    "ꦏꦫꦠꦺꦴꦤ꧀",
    "ꦧꦸꦢꦪ",
    "ꦱꦼꦗꦫꦃ",
    "ꦥꦱꦂ",
    "ꦢꦭꦤ꧀",
    "ꦏꦸꦛ",
    "ꦢꦺꦱ",
    "ꦱꦼꦏꦺꦴꦭꦃ",
)


@dataclass(frozen=True)
class FontPool:
    base_fonts: tuple[str, ...]
    extra_fonts: tuple[str, ...]
    missing_chars: dict[str, frozenset[str]]
    base_weight: float = 0.25

    def pick(self, text: str, rng: random.Random) -> str:
        text_chars = set(text)
        base_ok = [f for f in self.base_fonts if not (text_chars & self.missing_chars.get(f, frozenset()))]
        extra_ok = [f for f in self.extra_fonts if not (text_chars & self.missing_chars.get(f, frozenset()))]
        if base_ok and extra_ok:
            if rng.random() < self.base_weight:
                return rng.choice(base_ok)
            return rng.choice(extra_ok)
        if extra_ok:
            return rng.choice(extra_ok)
        if base_ok:
            return rng.choice(base_ok)
        all_fonts = self.base_fonts + self.extra_fonts
        return rng.choice(all_fonts)


@dataclass(frozen=True)
class RenderTask:
    idx: int
    text: str
    seed: int
    domain: VisualDomain
    out_dir: str
    prefix: str
    pad_digits: int = 6


_WORKER_POOL: FontPool | None = None
_WORKER_RENDERER: ShapingRenderer | None = None
_WORKER_AUGS: dict[VisualDomain, A.Compose] = {}


def _scan_missing_chars(font_paths: list[str], dict_chars: list[str]) -> dict[str, frozenset[str]]:
    missing: dict[str, frozenset[str]] = {}
    for fp in font_paths:
        face = freetype.Face(fp)
        absent = frozenset(ch for ch in dict_chars if face.get_char_index(ord(ch)) == 0)
        missing[fp] = absent
    return missing


def discover_training_fonts(dict_chars: list[str]) -> FontPool:
    output_dir = (ROOT / "output").resolve()
    base_fonts = sorted(
        str(p.resolve())
        for p in FONTS_DIR.glob("*.ttf")
        if output_dir not in p.resolve().parents
    )
    extra_fonts = sorted(
        str(p.resolve())
        for ext in ("*.ttf", "*.otf")
        for p in EXTRA_FONTS_DIR.glob(ext)
        if output_dir not in p.resolve().parents
    ) if EXTRA_FONTS_DIR.exists() else []

    assert base_fonts or extra_fonts, "No training fonts found in fonts/ or fonts/extra/."
    for fp in base_fonts + extra_fonts:
        assert output_dir not in Path(fp).resolve().parents, f"Refusing output/ font in training: {fp}"

    missing = _scan_missing_chars(base_fonts + extra_fonts, dict_chars)
    return FontPool(
        base_fonts=tuple(base_fonts),
        extra_fonts=tuple(extra_fonts),
        missing_chars=missing,
        base_weight=0.25,
    )


def discover_heldout_fonts(dict_chars: list[str]) -> FontPool | None:
    if not HELDOUT_FONTS_DIR.exists():
        return None
    held = sorted(
        str(p.resolve())
        for ext in ("*.ttf", "*.otf")
        for p in HELDOUT_FONTS_DIR.glob(ext)
    )
    if not held:
        return None
    missing = _scan_missing_chars(held, dict_chars)
    return FontPool(base_fonts=tuple(held), extra_fonts=(), missing_chars=missing, base_weight=1.0)


def _build_domain_augs() -> dict[VisualDomain, A.Compose]:
    return {
        VisualDomain.CLEAN_PDF: A.Compose([
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=0.5),
                A.MotionBlur(blur_limit=3, p=0.3),
            ], p=0.35),
            A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.45),
            A.Affine(
                rotate=(-1.8, 1.8),
                shear=(-1.5, 1.5),
                border_mode=cv2.BORDER_REPLICATE,
                p=0.4,
            ),
            A.ImageCompression(quality_range=(68, 95), p=0.45),
        ]),
        VisualDomain.CALLIGRAPHIC_SLANT: A.Compose([
            A.Affine(
                rotate=(-3.0, 3.0),
                shear=(-20.0, 20.0),
                fit_output=True,
                border_mode=cv2.BORDER_REPLICATE,
                p=0.9,
            ),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=0.5),
                A.MotionBlur(blur_limit=3, p=0.3),
            ], p=0.35),
            A.RandomBrightnessContrast(brightness_limit=0.14, contrast_limit=0.16, p=0.5),
            A.ImageCompression(quality_range=(62, 92), p=0.45),
        ]),
        VisualDomain.OUTDOOR_SIGN: A.Compose([
            A.Perspective(
                scale=(0.015, 0.055),
                keep_size=True,
                border_mode=cv2.BORDER_REPLICATE,
                p=0.75,
            ),
            A.Affine(
                rotate=(-2.5, 2.5),
                shear=(-4.0, 4.0),
                border_mode=cv2.BORDER_REPLICATE,
                p=0.45,
            ),
            A.GaussNoise(std_range=(0.015, 0.05), p=0.6),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=0.5),
                A.MotionBlur(blur_limit=3, p=0.4),
            ], p=0.45),
            A.RandomBrightnessContrast(brightness_limit=0.18, contrast_limit=0.18, p=0.6),
            A.ImageCompression(quality_range=(45, 88), p=0.7),
        ]),
        VisualDomain.SCANNED_DOC: A.Compose([
            A.GaussNoise(std_range=(0.02, 0.065), p=0.75),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=0.6),
                A.MotionBlur(blur_limit=3, p=0.25),
            ], p=0.55),
            A.RandomBrightnessContrast(brightness_limit=0.18, contrast_limit=0.2, p=0.6),
            A.Affine(
                rotate=(-2.0, 2.0),
                shear=(-2.0, 2.0),
                border_mode=cv2.BORDER_REPLICATE,
                p=0.45,
            ),
            A.ImageCompression(quality_range=(50, 88), p=0.65),
        ]),
    }


def _init_worker(pool: FontPool):
    global _WORKER_POOL, _WORKER_RENDERER, _WORKER_AUGS
    _WORKER_POOL = pool
    _WORKER_RENDERER = ShapingRenderer()
    _WORKER_AUGS = _build_domain_augs()


def _apply_illumination_gradient(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = arr.shape[:2]
    angle = rng.uniform(0.0, 2.0 * np.pi)
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    ramp = grid_x * np.cos(angle) + grid_y * np.sin(angle)
    strength = rng.uniform(0.10, 0.28)
    out = arr.astype(np.float32) * (1.0 + strength * ramp[..., None])

    if rng.random() < 0.45:
        cx = rng.uniform(-0.7, 0.7)
        cy = rng.uniform(-0.6, 0.6)
        sigma = rng.uniform(0.25, 0.55)
        glare = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / (2.0 * sigma * sigma))
        out += glare[..., None] * rng.uniform(22.0, 62.0)

    if rng.random() < 0.35:
        cx = rng.uniform(-0.8, 0.8)
        tilt = rng.uniform(-0.18, 0.18)
        sigma_x = rng.uniform(0.03, 0.11)
        streak = np.exp(-((grid_x - cx - tilt * grid_y) ** 2) / (2.0 * sigma_x * sigma_x))
        out += streak[..., None] * rng.uniform(45.0, 115.0)

    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_vertical_frame_edge(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    out = arr.copy()
    h, w = out.shape[:2]
    if h < 12 or w < 16:
        return out
    tone = rng.randint(10, 68)
    color = (tone, tone, tone)
    thickness = rng.randint(1, 2)
    side = rng.choices(("left", "right", "both"), weights=(0.45, 0.45, 0.10), k=1)[0]
    if side in ("left", "both"):
        x = rng.randint(0, min(3, w - 1))
        cv2.line(out, (x, 0), (x, h - 1), color, thickness=thickness, lineType=cv2.LINE_AA)
    if side in ("right", "both"):
        x = rng.randint(max(0, w - 4), w - 1)
        cv2.line(out, (x, 0), (x, h - 1), color, thickness=thickness, lineType=cv2.LINE_AA)
    return out


def _apply_border_bleed(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    out = arr.copy()
    h, w = out.shape[:2]
    if h < 16 or w < 24:
        return out
    tone = rng.randint(65, 165)
    color = (tone, tone, tone)
    thickness = rng.randint(1, 2)
    if rng.random() < 0.5:
        y = rng.randint(0, min(4, h - 1))
    else:
        y = rng.randint(max(0, h - 5), h - 1)
    x0 = rng.randint(0, max(0, w // 6))
    x1 = rng.randint(max(x0 + 8, (w * 2) // 3), w)
    cv2.line(out, (x0, y), (x1, y), color, thickness=thickness, lineType=cv2.LINE_AA)
    return out


def _sample_spec_for_domain(
    text: str,
    font_path: str,
    domain: VisualDomain,
    rng: random.Random,
) -> LineRenderSpec:
    pad_x = rng.randint(8, 16)
    pad_y = rng.randint(4, 12)

    if domain is VisualDomain.CLEAN_PDF:
        v = rng.randint(235, 255)
        bg = (v, v - rng.randint(0, 6), v - rng.randint(0, 12))
        ink_v = rng.randint(5, 50)
        ink = (ink_v, ink_v, ink_v)
        font_size = rng.randint(22, 42)
    elif domain is VisualDomain.CALLIGRAPHIC_SLANT:
        r = rng.randint(220, 248)
        bg = (r, r - rng.randint(4, 18), r - rng.randint(14, 38))
        ink_v = rng.randint(10, 60)
        ink = (ink_v, max(0, ink_v - rng.randint(0, 8)), max(0, ink_v - rng.randint(0, 14)))
        font_size = rng.randint(22, 40)
    elif domain is VisualDomain.OUTDOOR_SIGN:
        font_size = rng.randint(24, 42)
        if rng.random() < 0.70:
            r_rng, g_rng, b_rng = rng.choice(DARK_SIGN_PALETTES)
            bg = (rng.randint(*r_rng), rng.randint(*g_rng), rng.randint(*b_rng))
            if rng.random() < 0.65:
                lv = rng.randint(215, 255)
                ink = (lv, lv - rng.randint(0, 10), lv - rng.randint(0, 18))
            else:
                ink = (rng.randint(225, 255), rng.randint(205, 242), rng.randint(115, 175))
        else:
            v = rng.randint(182, 232)
            bg = (v, v - rng.randint(0, 10), v - rng.randint(0, 16))
            ink_v = rng.randint(12, 65)
            ink = (ink_v, ink_v, ink_v)
    else:
        v = rng.randint(195, 238)
        bg = (v, v - rng.randint(2, 14), v - rng.randint(5, 26))
        ink_v = rng.randint(30, 100)
        ink = (ink_v, ink_v, ink_v)
        font_size = rng.randint(20, 38)

    return LineRenderSpec(
        text=text,
        font_path=font_path,
        font_size=font_size,
        bg_color=bg,
        ink_color=ink,
        pad_x=pad_x,
        pad_y=pad_y,
    )


def _render_single(
    task: RenderTask,
    pool: FontPool,
    renderer: ShapingRenderer,
    augs: dict[VisualDomain, A.Compose],
) -> str:
    rng = random.Random(task.seed)
    font_path = pool.pick(task.text, rng)
    spec = _sample_spec_for_domain(task.text, font_path, task.domain, rng)
    arr = np.array(render_line(spec, renderer=renderer))

    if rng.random() < 0.55:
        h, w = arr.shape[:2]
        x_scale = rng.uniform(1.05, 1.65)
        new_w = max(1, int(round(w * x_scale)))
        arr = cv2.resize(arr, (new_w, h), interpolation=cv2.INTER_CUBIC)

    if task.domain is VisualDomain.CALLIGRAPHIC_SLANT:
        roll = rng.random()
        kernel = np.ones((2, 2), dtype=np.uint8)
        if roll < 0.35:
            arr = cv2.erode(arr, kernel, iterations=1)
        elif roll < 0.70:
            arr = cv2.dilate(arr, kernel, iterations=1)
    elif task.domain is VisualDomain.OUTDOOR_SIGN:
        is_light_ink = sum(spec.ink_color) > sum(spec.bg_color)
        kernel = np.ones((2, 2), dtype=np.uint8)
        if is_light_ink and rng.random() < 0.60:
            arr = cv2.dilate(arr, kernel, iterations=1)
        elif not is_light_ink and rng.random() < 0.35:
            arr = cv2.erode(arr, kernel, iterations=1)
        arr = _apply_illumination_gradient(arr, rng)
    elif task.domain is VisualDomain.SCANNED_DOC:
        if rng.random() < 0.50:
            arr = _apply_border_bleed(arr, rng)

    arr = augs[task.domain](image=arr)["image"]
    if task.domain in (VisualDomain.OUTDOOR_SIGN, VisualDomain.SCANNED_DOC) and rng.random() < 0.25:
        arr = _apply_vertical_frame_edge(arr, rng)

    out_dir = Path(task.out_dir)
    out_path = out_dir / f"{task.prefix}_{task.idx:0{task.pad_digits}d}.jpg"
    quality = rng.randint(78, 92)
    cv2.imwrite(str(out_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return f"{out_path.relative_to(ROOT).as_posix()}\t{task.text}"


def _render_task(task: RenderTask) -> str:
    assert _WORKER_POOL is not None and _WORKER_RENDERER is not None
    return _render_single(task, _WORKER_POOL, _WORKER_RENDERER, _WORKER_AUGS)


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


def _clean_jv(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text.strip())
    return DOUBLE_CECAK_RE.sub("\uA981", cleaned)


def _apply_scriptio_continua(text: str, rng: random.Random, prob: float = 0.70) -> str:
    if " " in text and rng.random() < prob:
        stripped = _clean_jv(text.replace(" ", ""))
        if len(stripped) >= 4:
            return stripped
    return text


def load_wikisource_split(
    path: Path,
    valid_chars: set[str],
    reserve_tail: int = WIKISOURCE_HELDOUT_TAIL,
) -> tuple[list[str], list[str]]:
    if not path.exists():
        return [], []
    raw_lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(raw_lines) <= reserve_tail:
        train_raw, held_raw = [], raw_lines
    else:
        train_raw, held_raw = raw_lines[:-reserve_tail], raw_lines[-reserve_tail:]

    def _filter(lines: list[str]) -> list[str]:
        out = []
        for line in lines:
            jv = _clean_jv(line)
            if 4 <= len(jv) <= 68 and all(ch in valid_chars for ch in jv):
                out.append(jv)
        return out

    return _filter(train_raw), _filter(held_raw)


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


def collect_transliterated_lines(
    target_count: int,
    to_javanese,
    valid_chars: set[str],
    text_file: str | None,
    seed: int,
) -> list[str]:
    if target_count <= 0:
        return []
    rng = random.Random(seed)
    lines: list[str] = []
    for doc in iter_text_source(text_file):
        words = doc.replace("\n", " ").split()
        i = 0
        while i < len(words) and len(lines) < target_count:
            chunk_len = rng.randint(2, 8)
            latin = " ".join(words[i : i + chunk_len])
            i += chunk_len
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    jv = _clean_jv(str(to_javanese(latin)))
            except Exception:
                continue
            if not (4 <= len(jv) <= 68) or any(ch not in valid_chars for ch in jv):
                continue
            jv = _apply_scriptio_continua(jv, rng, prob=0.70)
            if rng.random() < 0.05:
                if rng.random() < 0.7 and not jv.startswith("꧋") and len(jv) + 1 <= 68:
                    jv = "꧋" + jv
                if rng.random() < 0.7 and not jv.endswith("꧉") and len(jv) + 1 <= 68:
                    jv = jv + "꧉"
            lines.append(jv)
        if len(lines) >= target_count:
            break
    return lines


def _extract_word_pool(lines: list[str], max_words: int = 4000) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for tok in line.split():
            if 2 <= len(tok) <= 14 and tok not in seen:
                seen.add(tok)
                words.append(tok)
                if len(words) >= max_words:
                    return words
    return words if words else list(_FALLBACK_WORDS)


def _token_for_char(ch: str, base_words: list[str], rng: random.Random) -> str:
    if ch in _DIGITS:
        others = "".join(rng.choice(_DIGITS) for _ in range(rng.randint(2, 3)))
        digits = list(ch + others)
        rng.shuffle(digits)
        return "꧇" + "".join(digits) + "꧇"
    if ch in _SWARA_AND_VOCALIC:
        return rng.choice(_SWARA_EXAMPLES[ch])
    if ch == "\uA9B3":
        base = rng.choice(_REKAN_BASES)
        tail = rng.choice(("ꦂ", "ꦤ꧀", "ꦏ꧀", "ꦠ꧀", "ꦶ", "ꦸ", "ꦺ"))
        return base + "\uA9B3" + tail
    if ch in _COMBINING_FINALS:
        c1, c2 = rng.choice(_NGLEGENA), rng.choice(_NGLEGENA)
        return c1 + c2 + ch
    if ch in _COMBINING_VOWELS:
        c1, c2 = rng.choice(_NGLEGENA), rng.choice(_NGLEGENA)
        return c1 + ch + c2
    if ch in _COMBINING_MEDIALS:
        c1, c2 = rng.choice(_NGLEGENA), rng.choice(_NGLEGENA)
        return c1 + ch + c2 + rng.choice(("ꦃ", "ꦤ꧀", ""))
    if ch == "\uA9C0":
        c1, c2 = rng.choice(_NGLEGENA), rng.choice(_NGLEGENA)
        return c1 + c2 + "\uA9C0" + rng.choice(_NGLEGENA)
    if ch in _PADA_CHARS:
        w = rng.choice(base_words)
        if ch in ("꧁", "꧂"):
            return f"꧁{w}꧂"
        if ch in ("꧌", "꧍"):
            return f"꧌{w}꧍"
        if ch == "꧇":
            yr = "".join(rng.choice(_DIGITS) for _ in range(4))
            return f"꧇{yr}꧇"
        if ch in ("꧋", "꧃", "꧄", "꧅", "꧊"):
            return f"{ch}{w}"
        return f"{w}{ch}"
    c_tail = rng.choice(_NGLEGENA)
    vowel = rng.choice(("", "ꦶ", "ꦸ", "ꦺ", "ꦼ", "ꦴ"))
    return ch + vowel + c_tail + rng.choice(("", "ꦤ꧀", "ꦂ", "ꦃ"))


def generate_coverage_lines(
    target_count: int,
    dict_chars: list[str],
    base_words: list[str],
    valid_chars: set[str],
    seed: int,
) -> list[str]:
    if target_count <= 0:
        return []
    rng = random.Random(seed)
    pool = base_words if base_words else list(_FALLBACK_WORDS)
    lines: list[str] = []
    order = list(dict_chars)
    cursor = 0

    min_targets = (len(dict_chars) + target_count - 1) // target_count
    lo_targets = max(2, min_targets)
    hi_targets = max(4, lo_targets + 1)

    for _ in range(target_count):
        target_tokens: list[str] = []
        n_target = rng.randint(lo_targets, hi_targets)
        for _ in range(n_target):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            ch = order[cursor]
            cursor += 1
            target_tokens.append(_token_for_char(ch, pool, rng))

        ctx_tokens = [rng.choice(pool) for _ in range(rng.randint(1, 3))]
        sep = " " if rng.random() < 0.30 else ""
        tokens = target_tokens + ctx_tokens
        rng.shuffle(tokens)
        line = _clean_jv(sep.join(tokens))

        while len(line) > 68 and ctx_tokens:
            dropped = ctx_tokens.pop()
            tokens.remove(dropped)
            line = _clean_jv(sep.join(tokens))
        while len(line) > 68 and len(tokens) > 1:
            tokens.pop()
            line = _clean_jv(sep.join(tokens))
        if len(line) < 4:
            line = _clean_jv(line + rng.choice(pool))
        if len(line) <= 68 and all(c in valid_chars for c in line):
            lines.append(line)
        else:
            lines.append(_clean_jv(tokens[0][:68]))
    return lines


def _sample_domains(count: int, weights: dict[VisualDomain, float], rng: random.Random) -> list[VisualDomain]:
    domains = list(weights.keys())
    probs = [weights[d] for d in domains]
    return rng.choices(domains, weights=probs, k=count)


def build_val_v2(
    val_out_path: Path,
    heldout_ws_lines: list[str],
    dict_chars: list[str],
    valid_chars: set[str],
    seed: int,
    num_synth_val: int = 120,
) -> None:
    real_val_lines = (
        [l for l in VAL_LIST_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        if VAL_LIST_PATH.exists()
        else []
    )
    heldout_pool = discover_heldout_fonts(dict_chars)
    if heldout_pool is None:
        print(f"[WARN] Held-out fonts not found in {HELDOUT_FONTS_DIR}; falling back to {VAL_LIST_PATH} only.")
        val_out_path.write_text("\n".join(real_val_lines) + "\n", encoding="utf-8")
        print(f"[OK] Wrote {len(real_val_lines)} validation lines -> {val_out_path}")
        return

    VAL_V2_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 7777)

    ws_pool = list(heldout_ws_lines)
    rng.shuffle(ws_pool)
    n_ws = min(85, len(ws_pool))
    ws_selected = ws_pool[:n_ws]
    n_cov = num_synth_val - len(ws_selected)
    cov_words = _extract_word_pool(heldout_ws_lines, max_words=600)
    cov_selected = generate_coverage_lines(n_cov, dict_chars, cov_words, valid_chars, seed=seed + 8888)

    val_texts = ws_selected + cov_selected
    rng.shuffle(val_texts)
    domains = _sample_domains(len(val_texts), VAL_DOMAIN_WEIGHTS, rng)

    renderer = ShapingRenderer()
    augs = _build_domain_augs()
    synth_entries: list[str] = []
    for idx, (text, domain) in enumerate(zip(val_texts, domains)):
        task = RenderTask(
            idx=idx,
            text=text,
            seed=seed + 50000 + idx,
            domain=domain,
            out_dir=str(VAL_V2_DIR),
            prefix="val2",
            pad_digits=4,
        )
        synth_entries.append(_render_single(task, heldout_pool, renderer, augs))

    covered = set("".join(val_texts)) & set(dict_chars)
    combined = real_val_lines + synth_entries
    val_out_path.write_text("\n".join(combined) + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {len(combined)} validation lines ({len(real_val_lines)} real + "
        f"{len(synth_entries)} held-out synth, {len(covered)}/{len(dict_chars)} dict chars) -> {val_out_path}"
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--real-oversample", type=int, default=15)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--text-file", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--val-out", type=str, default="data/val_v2_list.txt")
    args = parser.parse_args()

    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    dict_chars = [l for l in DICT_PATH.read_text(encoding="utf-8").splitlines() if l]
    valid_chars = set(dict_chars) | {" "}

    font_pool = discover_training_fonts(dict_chars)
    print(
        f"[FONTS] Discovered {len(font_pool.base_fonts)} base + "
        f"{len(font_pool.extra_fonts)} extra training fonts "
        f"(base weight={font_pool.base_weight:.2f})"
    )

    ws_train_lines, ws_heldout_lines = load_wikisource_split(
        WIKISOURCE_PATH, valid_chars, reserve_tail=WIKISOURCE_HELDOUT_TAIL
    )
    print(
        f"[WIKISOURCE] Train pool={len(ws_train_lines)} lines | "
        f"Strictly held-out tail={len(ws_heldout_lines)} lines"
    )

    if args.fresh and MANIFEST_PATH.exists():
        MANIFEST_PATH.unlink()
        print(f"[FRESH] Removed existing {MANIFEST_PATH}; regenerating from index 0.")

    existing: list[str] = []
    if MANIFEST_PATH.exists():
        existing = [l for l in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[RESUME] Found {len(existing)} existing synthetic lines.")

    needed = max(0, args.num_samples - len(existing))
    if needed > 0:
        rng = random.Random(args.seed + len(existing))
        n_ws_target = int(round(needed * 0.55))
        n_wiki_target = int(round(needed * 0.37))
        n_cov_target = max(0, needed - n_ws_target - n_wiki_target)

        ws_chosen: list[str] = []
        if ws_train_lines:
            ws_shuffled = list(ws_train_lines)
            while len(ws_chosen) < n_ws_target:
                rng.shuffle(ws_shuffled)
                ws_chosen.extend(ws_shuffled[: n_ws_target - len(ws_chosen)])
            ws_chosen = [_apply_scriptio_continua(t, rng, prob=0.70) for t in ws_chosen]

        to_javanese = load_transliterator()
        print(f"[TEXT] Collecting {n_wiki_target} transliterated Wikipedia lines ...")
        wiki_chosen = collect_transliterated_lines(
            n_wiki_target,
            to_javanese,
            valid_chars,
            args.text_file,
            seed=args.seed + 101 + len(existing),
        )

        shortfall = (n_ws_target - len(ws_chosen)) + (n_wiki_target - len(wiki_chosen))
        n_cov_actual = n_cov_target + shortfall
        base_words = _extract_word_pool(ws_chosen[:4000] + wiki_chosen[:2000])
        cov_chosen = generate_coverage_lines(
            n_cov_actual,
            dict_chars,
            base_words,
            valid_chars,
            seed=args.seed + 202 + len(existing),
        )

        all_texts = ws_chosen + wiki_chosen + cov_chosen
        rng.shuffle(all_texts)
        all_texts = all_texts[:needed]

        covered_chars = set("".join(all_texts)) & set(dict_chars)
        double_cecak_count = sum(1 for t in all_texts if "\uA981\uA981" in t)
        print(
            f"[STATS] Sources: wikisource={len(ws_chosen)}, wikipedia={len(wiki_chosen)}, "
            f"coverage={len(cov_chosen)} | total={len(all_texts)}"
        )
        print(f"[STATS] Dictionary coverage: {len(covered_chars)}/{len(dict_chars)} chars covered")
        print(f"[STATS] Double-cecak (\\uA981\\uA981) count: {double_cecak_count}")

        domains = _sample_domains(len(all_texts), DOMAIN_WEIGHTS, rng)
        start_idx = len(existing)
        tasks = [
            RenderTask(
                idx=start_idx + offset,
                text=text,
                seed=args.seed + start_idx + offset,
                domain=domain,
                out_dir=str(SYNTH_DIR),
                prefix="synth",
                pad_digits=6,
            )
            for offset, (text, domain) in enumerate(zip(all_texts, domains))
        ]

        print(f"[RENDER] Parallel rendering {len(tasks)} lines with {args.workers} workers ...")
        with open(MANIFEST_PATH, "a", encoding="utf-8") as mf:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(font_pool,),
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

    val_out_path = Path(args.val_out)
    if not val_out_path.is_absolute():
        val_out_path = ROOT / val_out_path
    build_val_v2(
        val_out_path=val_out_path,
        heldout_ws_lines=ws_heldout_lines,
        dict_chars=dict_chars,
        valid_chars=valid_chars,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
