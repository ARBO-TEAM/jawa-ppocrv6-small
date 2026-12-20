import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from text_renderer import LineRenderSpec, ShapingRenderer

ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"
TOOLS_DIR = ROOT / "tools"
OUT_DIR = ROOT / "output"

for d in (FONTS_DIR, TOOLS_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def download_and_extract(url: str, dest_dir: Path, match_suffix: str = ".ttf"):
    zip_path = dest_dir / "tmp_download.zip"
    print(f"[DL] {url}")
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.lower().endswith(match_suffix) and "__MACOSX" not in member:
                target = dest_dir / Path(member).name
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                print(f"  -> {target.name}")
    zip_path.unlink(missing_ok=True)


def main():
    renderer = ShapingRenderer()
    print(f"[OK] Using shaping backend: {renderer.backend}")

    if not (FONTS_DIR / "NotoSansJavanese-Regular.ttf").exists():
        download_and_extract(
            "https://github.com/notofonts/javanese/releases/download/NotoSansJavanese-v2.005/NotoSansJavanese-v2.005.zip",
            FONTS_DIR,
        )
    if not any("TuladhaJejegOT" in p.name for p in FONTS_DIR.glob("*.ttf")):
        download_and_extract(
            "https://github.com/akufadhl/Tuladha-Jejeg-OT/releases/download/v0.05/Tuladha-Jejeg-OT-0.05.zip",
            FONTS_DIR,
        )

    repo_dir = TOOLS_DIR / "latintojavanese"
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/lantip/latintojavanese.git", str(repo_dir)],
            check=True,
        )

    test_text = "ꦲꦤꦕꦫꦏ ꦏ꧀ꦤ ꦏꦿꦸ ꦠꦭꦶꦁ"
    ttf_files = sorted(FONTS_DIR.glob("*.ttf"))
    assert ttf_files, "No .ttf fonts found!"

    rendered = []
    for ttf in ttf_files:
        spec = LineRenderSpec(
            text=test_text,
            font_path=str(ttf),
            font_size=32,
            bg_color=(255, 255, 255),
            ink_color=(0, 0, 0),
            pad_x=12,
            pad_y=12,
        )
        rendered.append((ttf.name, renderer.render(spec)))

    label_x = 20
    sample_x = 300
    row_gap = 16
    canvas_w = max(900, sample_x + max(im.width for _, im in rendered) + 20)
    canvas_h = 20 + sum(max(40, im.height) + row_gap for _, im in rendered) + 20

    img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 20
    for font_name, line_img in rendered:
        row_h = max(40, line_img.height)
        draw.text((label_x, y + max(0, (row_h - 12) // 2)), f"{font_name}:", fill=(100, 100, 100))
        img.paste(line_img, (sample_x, y))
        y += row_h + row_gap

    out_path = OUT_DIR / "font_check.png"
    img.save(out_path)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
