import argparse
import json
import random
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from rapidfuzz.distance import Levenshtein

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from text_renderer import LineRenderSpec, ShapingRenderer, render_line

ROOT = Path(__file__).resolve().parent.parent
DICT_PATH = ROOT / "data" / "dict" / "jawa_dict.txt"
VAL_LIST_PATH = ROOT / "data" / "val_list.txt"
WIKISOURCE_PATH = ROOT / "data" / "wikisource_jawa.txt"
BENCH_ROOT = ROOT / "output" / "real_world_test"
BENCH_MANIFEST = BENCH_ROOT / "bench_manifest.json"
BENCH_UNSEEN_DIR = BENCH_ROOT / "bench_unseen89"
HELDOUT_FONTS_DIR = BENCH_ROOT / "heldout_fonts"
DEFAULT_ONNX = ROOT / "output" / "onnx" / "jawa_ppocrv6_small.onnx"
BENCH_SEED = 1337
WIKISOURCE_HELDOUT_TAIL = 200
DOUBLE_CECAK_RE = re.compile(r"\uA981+")

SUITE_ORDER = (
    "val_real_noto",
    "unseen_fonts_89ch",
    "wikimedia_udhr_calligraphic",
    "wikimedia_real_signs",
)

SUITE_C_ITEMS = (
    (
        "output/real_world_test/bench_crops/udhr_full.png",
        "꧋ꦱꦧꦼꦤ꧀ꦲꦸꦮꦺꦴꦁꦏꦭꦲꦶꦫꦏꦺꦩꦂꦢꦶꦏꦭꦤ꧀ꦢꦂꦧꦺꦩꦂꦠꦧꦠ꧀ꦭꦤ꧀ꦲꦏ꧀ꦲꦏ꧀ꦏꦁꦥꦝ꧉",
        "udhr_full",
    ),
)

SUITE_D_ITEMS = (
    (
        "output/real_world_test/bench_crops/sign_banyuraden.jpg",
        "ꦥꦼꦩꦼꦫꦶꦤ꧀ꦠꦃꦏꦭꦸꦫꦃꦲꦤ꧀ꦧꦚꦸꦫꦢꦺꦤ꧀",
        "sign_banyuraden",
    ),
    (
        "output/real_world_test/bench_crops/sign_surakarta_l1.jpg",
        "꧋ꦥꦼꦩꦼꦫꦶꦤ꧀ꦠꦃꦏꦺꦴꦠꦱꦸꦫꦏꦂꦠ",
        "sign_surakarta_l1",
    ),
    (
        "output/real_world_test/bench_crops/sign_surakarta_l2.jpg",
        "ꦏꦼꦕꦩꦠꦤ꧀ꦥꦱꦂꦏ꧀ꦭꦶꦮꦺꦴꦤ꧀",
        "sign_surakarta_l2",
    ),
    (
        "output/real_world_test/bench_crops/sign_surakarta_l3.jpg",
        "꧋ꦏꦼꦭꦸꦫꦃꦲꦤ꧀ꦧꦭꦸꦮꦂꦠꦶ꧉",
        "sign_surakarta_l3",
    ),
    (
        "output/real_world_test/bench_crops/sign_slamet_riyadi.jpg",
        "ꦢꦭꦤ꧀ꦧꦿꦶꦒ꧀ꦗꦺꦤ꧀ꦱ꧀ꦭꦩꦼꦠ꧀ꦫꦶꦪꦢꦶ",
        "sign_slamet_riyadi",
    ),
)

_NGLEGENA = tuple("ꦏꦒꦔꦕꦗꦚꦛꦝꦠꦢꦤꦥꦧꦩꦪꦫꦭꦮꦱꦲ")
_REKAN_BASES = tuple("ꦏꦢꦥꦗꦒꦲꦱ")
_DIGITS = tuple("꧐꧑꧒꧓꧔꧕꧖꧗꧘꧙")
_COMBINING_VOWELS = frozenset("\uA9B4\uA9B5\uA9B6\uA9B7\uA9B8\uA9B9\uA9BA\uA9BB\uA9BC")
_COMBINING_MEDIALS = frozenset("\uA9BD\uA9BE\uA9BF")
_COMBINING_FINALS = frozenset("\uA980\uA981\uA982\uA983")
_PADA_CHARS = frozenset("\uA9C1\uA9C2\uA9C3\uA9C4\uA9C5\uA9C6\uA9C7\uA9C8\uA9C9\uA9CA\uA9CB\uA9CC\uA9CD\uA9CF")
_SWARA_AND_VOCALIC = frozenset("\uA984\uA985\uA986\uA987\uA988\uA989\uA98A\uA98B\uA98C\uA98D\uA98E")

_DARK_SIGN_PALETTES = (
    ((22, 50), (72, 112), (48, 82)),
    ((22, 46), (44, 82), (92, 138)),
    ((128, 178), (28, 52), (28, 52)),
    ((24, 48), (24, 48), (28, 52)),
)


@dataclass(frozen=True)
class BenchSample:
    path: str
    gt: str
    tag: str


def _clean_jv(text: str) -> str:
    return DOUBLE_CECAK_RE.sub("\uA981", unicodedata.normalize("NFC", text.strip()))


def _short_unit_for_char(ch: str, rng: random.Random) -> str:
    if ch in _DIGITS:
        return ch
    if ch in _SWARA_AND_VOCALIC:
        return ch
    if ch == "\uA9B3":
        return rng.choice(_REKAN_BASES) + ch
    if ch in _COMBINING_FINALS:
        return rng.choice(_NGLEGENA) + ch
    if ch in _COMBINING_VOWELS:
        return rng.choice(_NGLEGENA) + ch
    if ch in _COMBINING_MEDIALS:
        return rng.choice(_NGLEGENA) + ch
    if ch == "\uA9C0":
        return rng.choice(_NGLEGENA) + ch + rng.choice(_NGLEGENA)
    if ch in _PADA_CHARS:
        return ch
    return ch


def _build_10_coverage_lines(dict_chars: list[str], valid_chars: set[str], rng: random.Random) -> list[str]:
    ordered = list(dict_chars)
    rng.shuffle(ordered)
    groups: list[list[str]] = [[] for _ in range(10)]
    for i, ch in enumerate(ordered):
        groups[i % 10].append(ch)

    lines: list[str] = []
    for grp in groups:
        digits = [c for c in grp if c in _DIGITS]
        others = [c for c in grp if c not in _DIGITS]
        tokens = [_short_unit_for_char(c, rng) for c in others]
        if digits:
            tokens.append("꧇" + "".join(digits) + "꧇")
        rng.shuffle(tokens)
        line = _clean_jv(" ".join(tokens))
        assert all(c in valid_chars for c in line), f"Invalid char in coverage line: {line!r}"
        lines.append(line)

    covered = set("".join(lines)) & set(dict_chars)
    missing = set(dict_chars) - covered
    assert not missing, f"Suite B coverage missing {len(missing)} chars: {[hex(ord(c)) for c in missing]}"
    return lines


def _apply_deterministic_sign_fx(arr: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    h, w = arr.shape[:2]
    angle = rng.uniform(0.0, 2.0 * np.pi)
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    ramp = gx * np.cos(angle) + gy * np.sin(angle)
    lit = arr.astype(np.float32) * (1.0 + rng.uniform(0.12, 0.24) * ramp[..., None])

    noise = np_rng.normal(0.0, rng.uniform(3.0, 7.5), size=arr.shape).astype(np.float32)
    out = np.clip(lit + noise, 0, 255).astype(np.uint8)

    dx = w * rng.uniform(0.008, 0.022)
    dy = h * rng.uniform(0.02, 0.055)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array([
        [rng.uniform(0, dx), rng.uniform(0, dy)],
        [w - 1 - rng.uniform(0, dx), rng.uniform(0, dy)],
        [w - 1 - rng.uniform(0, dx), h - 1 - rng.uniform(0, dy)],
        [rng.uniform(0, dx), h - 1 - rng.uniform(0, dy)],
    ], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(out, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _render_suite_b(dict_chars: list[str], valid_chars: set[str]) -> list[BenchSample]:
    heldout_fonts = sorted(
        str(p.resolve())
        for ext in ("*.ttf", "*.otf")
        for p in HELDOUT_FONTS_DIR.glob(ext)
    )
    if len(heldout_fonts) < 2:
        raise FileNotFoundError(f"Expected 2 held-out fonts in {HELDOUT_FONTS_DIR}, found {len(heldout_fonts)}.")

    raw_ws = [l for l in WIKISOURCE_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    tail_ws = []
    for line in raw_ws[-WIKISOURCE_HELDOUT_TAIL:]:
        jv = _clean_jv(line)
        if 4 <= len(jv) <= 68 and all(c in valid_chars for c in jv):
            tail_ws.append(jv)

    rng = random.Random(BENCH_SEED)
    long_candidates = [l for l in tail_ws if 42 <= len(l) <= 60]
    if len(long_candidates) < 5:
        raise RuntimeError(f"Expected >=5 long (42-60 char) reserved Wikisource lines, found {len(long_candidates)}.")
    rng.shuffle(long_candidates)
    stress_long = long_candidates[:5]
    used = set(stress_long)

    remaining = [l for l in tail_ws if l not in used]
    rng.shuffle(remaining)
    ws_20 = remaining[:20]
    stress_sign = remaining[20:25]
    cov_10 = _build_10_coverage_lines(dict_chars, valid_chars, rng)

    BENCH_UNSEEN_DIR.mkdir(parents=True, exist_ok=True)
    renderer = ShapingRenderer()

    plan: list[tuple[str, str]] = (
        [(t, "ws") for t in ws_20]
        + [(t, "cov89") for t in cov_10]
        + [(t, "stress_long") for t in stress_long]
        + [(t, "stress_sign") for t in stress_sign]
    )
    assert len(plan) == 40

    samples: list[BenchSample] = []
    for idx, (text, kind) in enumerate(plan):
        item_rng = random.Random(BENCH_SEED + idx * 31)
        np_rng = np.random.default_rng(BENCH_SEED + idx * 31)
        font_path = heldout_fonts[idx % len(heldout_fonts)]

        if kind == "stress_sign":
            r_rng, g_rng, b_rng = _DARK_SIGN_PALETTES[idx % len(_DARK_SIGN_PALETTES)]
            bg = (item_rng.randint(*r_rng), item_rng.randint(*g_rng), item_rng.randint(*b_rng))
            if idx % 2 == 0:
                lv = item_rng.randint(228, 255)
                ink = (lv, lv - item_rng.randint(0, 8), lv - item_rng.randint(0, 14))
            else:
                ink = (item_rng.randint(230, 255), item_rng.randint(212, 240), item_rng.randint(120, 170))
            font_size = item_rng.randint(28, 36)
        else:
            v = item_rng.randint(232, 252)
            bg = (v, v - item_rng.randint(0, 8), v - item_rng.randint(0, 14))
            iv = item_rng.randint(12, 48)
            ink = (iv, iv, iv)
            font_size = item_rng.randint(26, 36)

        spec = LineRenderSpec(
            text=text,
            font_path=font_path,
            font_size=font_size,
            bg_color=bg,
            ink_color=ink,
            pad_x=14,
            pad_y=16,
        )
        arr = np.array(render_line(spec, renderer=renderer))
        if kind == "stress_sign":
            arr = _apply_deterministic_sign_fx(arr, item_rng, np_rng)
            jpeg_q = 76
        else:
            jpeg_q = 90

        out_path = BENCH_UNSEEN_DIR / f"unseen_{idx:02d}_{kind}.jpg"
        cv2.imwrite(str(out_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
        samples.append(BenchSample(
            path=out_path.relative_to(ROOT).as_posix(),
            gt=text,
            tag=f"{kind}:{Path(font_path).stem}",
        ))
    return samples


def build_or_load_manifest(dict_chars: list[str], rebuild: bool = False) -> dict[str, list[BenchSample]]:
    if BENCH_MANIFEST.exists() and not rebuild:
        raw = json.loads(BENCH_MANIFEST.read_text(encoding="utf-8"))
        suites = {
            name: [BenchSample(**item) for item in raw["suites"][name]]
            for name in SUITE_ORDER
        }
        all_exist = all((ROOT / s.path).exists() for items in suites.values() for s in items)
        if all_exist:
            return suites

    valid_chars = set(dict_chars) | {" "}
    suite_a = []
    for i, line in enumerate(VAL_LIST_PATH.read_text(encoding="utf-8").splitlines()):
        if not line.strip() or "\t" not in line:
            continue
        rel_path, gt = line.split("\t", 1)
        suite_a.append(BenchSample(path=rel_path, gt=gt, tag=f"val_{i:02d}"))

    suite_b = _render_suite_b(dict_chars, valid_chars)
    suite_c = [BenchSample(path=p, gt=gt, tag=tag) for p, gt, tag in SUITE_C_ITEMS]
    suite_d = [BenchSample(path=p, gt=gt, tag=tag) for p, gt, tag in SUITE_D_ITEMS]

    suites = {
        "val_real_noto": suite_a,
        "unseen_fonts_89ch": suite_b,
        "wikimedia_udhr_calligraphic": suite_c,
        "wikimedia_real_signs": suite_d,
    }
    for suite_name, items in suites.items():
        for item in items:
            if not (ROOT / item.path).exists():
                raise FileNotFoundError(f"Missing benchmark asset in {suite_name}: {ROOT / item.path}")

    cov_chars = set("".join(s.gt for s in suite_b)) & set(dict_chars)
    payload = {
        "seed": BENCH_SEED,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "suite_b_dict_coverage": f"{len(cov_chars)}/{len(dict_chars)}",
        "suites": {
            name: [{"path": s.path, "gt": s.gt, "tag": s.tag} for s in suites[name]]
            for name in SUITE_ORDER
        },
    }
    BENCH_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    BENCH_MANIFEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[BENCH] Built immutable benchmark manifest ({len(cov_chars)}/{len(dict_chars)} dict chars in Suite B) -> {BENCH_MANIFEST}")
    return suites


def preprocess_dynamic(
    img_path: Path,
    target_h: int = 48,
    max_w: int = 1024,
    min_w: int = 32,
    x_scale: float = 1.0,
) -> tuple[np.ndarray, int, int]:
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")
    h, w = img.shape[:2]
    eff_max_w = max(max_w, int(np.ceil(max_w * x_scale)))
    resized_w = max(1, min(eff_max_w, int(np.ceil(target_h * (w / float(h)) * x_scale))))
    padded_w = max(min_w, ((resized_w + 7) // 8) * 8)
    resized = (cv2.resize(img, (resized_w, target_h)).astype(np.float32) / 255.0 - 0.5) / 0.5
    padded = np.zeros((target_h, padded_w, 3), dtype=np.float32)
    padded[:, :resized_w, :] = resized
    tensor = np.transpose(padded, (2, 0, 1))[None, ...]
    return tensor, w, padded_w


def ctc_decode(preds: np.ndarray, charset: list[str]) -> str:
    idxs = preds.argmax(axis=2)[0]
    chars, prev = [], -1
    for i in idxs:
        if i != 0 and i != prev and i < len(charset):
            chars.append(charset[i])
        prev = i
    return "".join(chars)


def evaluate_suite(
    sess: ort.InferenceSession,
    in_name: str,
    samples: list[BenchSample],
    charset: list[str],
    x_scale: float = 1.0,
) -> dict:
    latencies: list[float] = []
    norm_sims: list[float] = []
    exact = 0
    details: list[dict] = []

    for sample in samples:
        x, orig_w, model_w = preprocess_dynamic(ROOT / sample.path, x_scale=x_scale)
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: x})[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        pred = ctc_decode(out, charset)

        is_exact = pred == sample.gt
        sim = float(Levenshtein.normalized_similarity(pred, sample.gt))
        if is_exact:
            exact += 1
        latencies.append(latency_ms)
        norm_sims.append(sim)
        details.append({
            "tag": sample.tag,
            "path": sample.path,
            "orig_w": orig_w,
            "model_w": model_w,
            "latency_ms": round(latency_ms, 2),
            "exact": is_exact,
            "norm_edit_dis": round(sim, 4),
            "gt": sample.gt,
            "pred": pred,
        })

    total = len(samples)
    return {
        "samples": total,
        "exact": exact,
        "exact_acc": exact / total if total else 0.0,
        "norm_edit_dis": float(np.mean(norm_sims)) if norm_sims else 0.0,
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "details": details,
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Immutable 4-suite real-world benchmark for Jawa-PP-OCRv6-Small")
    parser.add_argument("--onnx", type=str, default=str(DEFAULT_ONNX))
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--rebuild-bench", action="store_true")
    parser.add_argument("--x-scale", type=float, default=1.0)
    args = parser.parse_args()
    assert args.x_scale > 0, "--x-scale must be positive"

    onnx_path = Path(args.onnx)
    if not onnx_path.is_absolute():
        onnx_path = ROOT / onnx_path
    assert onnx_path.exists(), f"ONNX model not found: {onnx_path}"

    dict_chars = [l for l in DICT_PATH.read_text(encoding="utf-8").splitlines() if l]
    charset = ["<blank>"] + dict_chars + [" "]
    suites = build_or_load_manifest(dict_chars, rebuild=args.rebuild_bench)

    ort.set_default_logger_severity(3)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    results: dict[str, dict] = {}
    for name in SUITE_ORDER:
        results[name] = evaluate_suite(sess, in_name, suites[name], charset, x_scale=args.x_scale)

    size_mb = onnx_path.stat().st_size / 1e6
    print(f"\nModel: {onnx_path} ({size_mb:.2f} MB) | x_scale={args.x_scale:.2f}")
    print(f"{'Suite':<30} {'Exact':>10} {'Exact%':>8} {'NormED':>8} {'Latency(ms)':>12}")
    print("-" * 74)
    for name in SUITE_ORDER:
        r = results[name]
        exact_str = f"{r['exact']}/{r['samples']}"
        print(
            f"{name:<30} {exact_str:>10} {r['exact_acc'] * 100:>7.2f}% "
            f"{r['norm_edit_dis']:>8.4f} {r['avg_latency_ms']:>12.2f}"
        )

    for name in ("wikimedia_udhr_calligraphic", "wikimedia_real_signs"):
        print(f"\n=== {name} ===")
        for d in results[name]["details"]:
            print(f"[{d['tag']}] norm_ed={d['norm_edit_dis']:.4f} | w={d['orig_w']}->{d['model_w']}px | {d['latency_ms']:.2f} ms")
            print(f"  GT  : {d['gt']}")
            print(f"  PRED: {d['pred']}")

    if args.out_json:
        out_path = Path(args.out_json)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "model": str(onnx_path),
            "size_mb": round(size_mb, 3),
            "x_scale": args.x_scale,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "suites": {
                name: {
                    "samples": results[name]["samples"],
                    "exact": results[name]["exact"],
                    "exact_acc": round(results[name]["exact_acc"], 6),
                    "norm_edit_dis": round(results[name]["norm_edit_dis"], 6),
                    "avg_latency_ms": round(results[name]["avg_latency_ms"], 3),
                    "details": results[name]["details"] if name in ("wikimedia_udhr_calligraphic", "wikimedia_real_signs") else None,
                }
                for name in SUITE_ORDER
            },
        }
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n[OK] Saved benchmark report -> {out_path}")


if __name__ == "__main__":
    main()
