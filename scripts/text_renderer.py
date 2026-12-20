from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features


@dataclass(frozen=True)
class LineRenderSpec:
    text: str
    font_path: str
    font_size: int
    bg_color: tuple[int, int, int]
    ink_color: tuple[int, int, int]
    pad_x: int
    pad_y: int


def detect_shaping_backend() -> str:
    if features.check("raqm"):
        return "raqm"
    try:
        import freetype  # noqa: F401
        import uharfbuzz  # noqa: F401

        return "harfbuzz"
    except ImportError as exc:
        raise RuntimeError(
            "No complex-script shaping backend available. "
            "Install Pillow with libraqm or install uharfbuzz and freetype-py."
        ) from exc


def _bitmap_to_alpha(bitmap: Any, freetype_mod: Any) -> np.ndarray:
    w, h = bitmap.width, bitmap.rows
    if w <= 0 or h <= 0:
        return np.empty((0, 0), dtype=np.uint8)

    pitch = abs(bitmap.pitch)
    raw = np.asarray(bitmap.buffer, dtype=np.uint8)
    if raw.size == 0:
        return np.empty((0, 0), dtype=np.uint8)

    if bitmap.pixel_mode == freetype_mod.FT_PIXEL_MODE_MONO:
        row_bytes = raw.size // h
        packed = raw.reshape((h, row_bytes))
        alpha = np.unpackbits(packed, axis=1)[:, :w] * 255
    elif pitch >= w and raw.size == h * pitch:
        alpha = raw.reshape((h, pitch))[:, :w]
    elif raw.size == h * w:
        alpha = raw.reshape((h, w))
    else:
        row_stride = raw.size // h
        alpha = raw.reshape((h, row_stride))[:, :w]

    if bitmap.pitch < 0:
        alpha = alpha[::-1]
    return alpha


class ShapingRenderer:
    def __init__(self, backend: str | None = None):
        self.backend = backend or detect_shaping_backend()
        if self.backend not in ("raqm", "harfbuzz"):
            raise ValueError(f"Unsupported shaping backend: {self.backend!r}")
        self._raqm_fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._font_bytes: dict[str, bytes] = {}
        self._hb_cache: dict[tuple[str, int], tuple[bytes, Any, Any, Any, Any]] = {}

    def _get_raqm_font(self, font_path: str, font_size: int) -> ImageFont.FreeTypeFont:
        key = (font_path, font_size)
        font = self._raqm_fonts.get(key)
        if font is None:
            font = ImageFont.truetype(font_path, font_size, layout_engine=ImageFont.Layout.RAQM)
            self._raqm_fonts[key] = font
        return font

    def _get_hb_resources(self, font_path: str, font_size: int):
        key = (font_path, font_size)
        cached = self._hb_cache.get(key)
        if cached is not None:
            return cached

        import freetype
        import uharfbuzz as hb

        font_bytes = self._font_bytes.get(font_path)
        if font_bytes is None:
            with open(font_path, "rb") as f:
                font_bytes = f.read()
            self._font_bytes[font_path] = font_bytes

        blob = hb.Blob(font_bytes)
        hb_face = hb.Face(blob)
        hb_font = hb.Font(hb_face)
        hb_font.scale = (font_size * 64, font_size * 64)

        ft_face = freetype.Face(io.BytesIO(font_bytes))
        ft_face.set_pixel_sizes(0, font_size)

        # Keep bytes, blob, and face alive alongside hb_font and ft_face.
        entry = (font_bytes, blob, hb_face, hb_font, ft_face)
        self._hb_cache[key] = entry
        return entry

    def _render_raqm(self, spec: LineRenderSpec) -> Image.Image:
        font = self._get_raqm_font(spec.font_path, spec.font_size)
        dummy = Image.new("RGB", (10, 10))
        bbox = ImageDraw.Draw(dummy).textbbox((0, 0), spec.text, font=font)
        w = max(bbox[2] - bbox[0], 10)
        h = max(bbox[3] - bbox[1], 10)

        img = Image.new("RGB", (w + 2 * spec.pad_x, h + 2 * spec.pad_y), spec.bg_color)
        draw = ImageDraw.Draw(img)
        draw.text(
            (spec.pad_x - bbox[0], spec.pad_y - bbox[1]),
            spec.text,
            font=font,
            fill=spec.ink_color,
        )
        return img

    def _render_harfbuzz(self, spec: LineRenderSpec) -> Image.Image:
        import freetype
        import uharfbuzz as hb

        _, _, _, hb_font, ft_face = self._get_hb_resources(spec.font_path, spec.font_size)
        buf = hb.Buffer()
        buf.add_str(spec.text)
        buf.guess_segment_properties()
        hb.shape(hb_font, buf)

        pen_x = 0.0
        pen_y = 0.0
        placed: list[tuple[int, int, np.ndarray]] = []
        min_x = float("inf")
        min_y = float("inf")
        max_x = float("-inf")
        max_y = float("-inf")

        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            ft_face.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER)
            slot = ft_face.glyph
            bitmap = slot.bitmap
            if bitmap.width > 0 and bitmap.rows > 0:
                alpha = _bitmap_to_alpha(bitmap, freetype)
                gx = int(round(pen_x + pos.x_offset / 64.0 + slot.bitmap_left))
                gy = int(round(pen_y - pos.y_offset / 64.0 - slot.bitmap_top))
                gh, gw = alpha.shape
                placed.append((gx, gy, alpha))
                if gx < min_x:
                    min_x = gx
                if gy < min_y:
                    min_y = gy
                if gx + gw > max_x:
                    max_x = gx + gw
                if gy + gh > max_y:
                    max_y = gy + gh
            pen_x += pos.x_advance / 64.0
            pen_y -= pos.y_advance / 64.0

        if not placed:
            w = max(10, int(round(abs(pen_x))))
            h = max(10, spec.font_size)
            return Image.new("RGB", (w + 2 * spec.pad_x, h + 2 * spec.pad_y), spec.bg_color)

        tight_w = max(1, int(max_x - min_x))
        tight_h = max(1, int(max_y - min_y))
        canvas_w = tight_w + 2 * spec.pad_x
        canvas_h = tight_h + 2 * spec.pad_y

        canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.float32)
        canvas[:, :] = spec.bg_color
        ink = np.asarray(spec.ink_color, dtype=np.float32)

        origin_x = int(min_x) - spec.pad_x
        origin_y = int(min_y) - spec.pad_y
        for gx, gy, alpha in placed:
            x0 = gx - origin_x
            y0 = gy - origin_y
            gh, gw = alpha.shape
            a = (alpha.astype(np.float32) / 255.0)[..., None]
            region = canvas[y0 : y0 + gh, x0 : x0 + gw]
            canvas[y0 : y0 + gh, x0 : x0 + gw] = region * (1.0 - a) + ink * a

        rgb = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
        return Image.fromarray(rgb, mode="RGB")

    def render(self, spec: LineRenderSpec) -> Image.Image:
        if self.backend == "raqm":
            return self._render_raqm(spec)
        return self._render_harfbuzz(spec)


_DEFAULT_RENDERER: ShapingRenderer | None = None


def render_line(spec: LineRenderSpec, renderer: ShapingRenderer | None = None) -> Image.Image:
    global _DEFAULT_RENDERER
    if renderer is None:
        if _DEFAULT_RENDERER is None:
            _DEFAULT_RENDERER = ShapingRenderer()
        renderer = _DEFAULT_RENDERER
    return renderer.render(spec)
