import argparse
import json
import random
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "data" / "real"
DICT_PATH = ROOT / "data" / "dict" / "jawa_dict.txt"
REAL_DIR.mkdir(parents=True, exist_ok=True)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    x_sorted = pts[np.argsort(pts[:, 0])]
    left = x_sorted[:2]
    right = x_sorted[2:]
    tl, bl = left[np.argsort(left[:, 1])]
    tr, br = right[np.argsort(right[:, 1])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _crop_quad(img: np.ndarray, points: list) -> np.ndarray | None:
    if len(points) != 4:
        return None
    img_h, img_w = img.shape[:2]
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    pts[:, 0] = np.clip(pts[:, 0], 0, max(0, img_w - 1))
    pts[:, 1] = np.clip(pts[:, 1], 0, max(0, img_h - 1))
    ordered = _order_quad_points(pts)

    crop_w = int(round(max(
        float(np.linalg.norm(ordered[0] - ordered[1])),
        float(np.linalg.norm(ordered[2] - ordered[3])),
    )))
    crop_h = int(round(max(
        float(np.linalg.norm(ordered[0] - ordered[3])),
        float(np.linalg.norm(ordered[1] - ordered[2])),
    )))
    if crop_w < 2 or crop_h < 2:
        return None

    dst = np.array(
        [[0, 0], [crop_w, 0], [crop_w, crop_h], [0, crop_h]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    crop = cv2.warpPerspective(
        img,
        matrix,
        (crop_w, crop_h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    if crop.shape[0] / float(crop.shape[1]) >= 1.5:
        crop = np.rot90(crop)
    return crop


def _resolve_image_path(
    rel_img: str,
    label_dir: Path,
    snapshot_dir: Path,
    by_name: dict[str, Path],
) -> Path | None:
    rel_norm = rel_img.replace("\\", "/")
    candidates = [
        label_dir / rel_norm,
        snapshot_dir / rel_norm,
        label_dir / Path(rel_norm).name,
        snapshot_dir / Path(rel_norm).name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return by_name.get(Path(rel_norm).name)


def main(val_size: int = 30, seed: int = 42):
    valid_chars = set(DICT_PATH.read_text(encoding="utf-8").splitlines()) | {" "}
    print("[HF] Downloading setilanaji/aksara-jawa-ocr snapshot ...")
    snapshot_dir = Path(
        snapshot_download(repo_id="setilanaji/aksara-jawa-ocr", repo_type="dataset")
    )

    label_file = snapshot_dir / "Label.txt"
    if not label_file.is_file():
        label_file = next(snapshot_dir.rglob("Label.txt"), None)
    if label_file is None or not label_file.is_file():
        raise FileNotFoundError(f"Label.txt not found inside {snapshot_dir}")

    files_by_name = {
        p.name: p for p in snapshot_dir.rglob("*") if p.is_file()
    }

    records: list[tuple[str, str]] = []
    unknown_chars: set[str] = set()
    img_cache: dict[Path, np.ndarray] = {}
    crop_idx = 0

    for raw_line in label_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or "\t" not in line:
            continue
        rel_img, payload = line.split("\t", 1)
        img_path = _resolve_image_path(rel_img, label_file.parent, snapshot_dir, files_by_name)
        if img_path is None:
            print(f"[WARN] Source image not found for entry: {rel_img}")
            continue

        img = img_cache.get(img_path)
        if img is None:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] Failed to decode image: {img_path}")
                continue
            img_cache[img_path] = img

        entries = json.loads(payload)
        for entry in entries:
            if entry.get("illegibility"):
                continue
            text = unicodedata.normalize("NFC", str(entry.get("transcription", "")).strip())
            if not text:
                continue
            points = entry.get("points")
            if not points:
                continue
            crop = _crop_quad(img, points)
            if crop is None:
                continue

            for ch in text:
                if ch not in valid_chars:
                    unknown_chars.add(ch)

            out_path = REAL_DIR / f"real_{crop_idx:05d}.jpg"
            cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            records.append((out_path.relative_to(ROOT).as_posix(), text))
            crop_idx += 1

    if not records:
        raise RuntimeError(f"No valid crops extracted from {label_file}")

    if unknown_chars:
        print(
            f"[WARN] {len(unknown_chars)} chars NOT in jawa_dict.txt:",
            [f"{c} (U+{ord(c):04X})" for c in sorted(unknown_chars)],
        )
    else:
        print("[OK] 0% <unk> characters against jawa_dict.txt!")

    actual_val = min(val_size, max(1, int(round(len(records) * 0.2))))
    random.seed(seed)
    random.shuffle(records)

    val_records = records[:actual_val]
    train_records = records[actual_val:]

    (ROOT / "data" / "val_list.txt").write_text(
        "\n".join(f"{p}\t{t}" for p, t in val_records) + "\n",
        encoding="utf-8",
    )
    (ROOT / "data" / "real_train_list.txt").write_text(
        "\n".join(f"{p}\t{t}" for p, t in train_records) + "\n",
        encoding="utf-8",
    )
    print(
        f"[OK] Extracted {len(records)} crops -> "
        f"val_list.txt ({len(val_records)}) & real_train_list.txt ({len(train_records)})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    cli_args = parser.parse_args()
    main(val_size=cli_args.val_size, seed=cli_args.seed)
