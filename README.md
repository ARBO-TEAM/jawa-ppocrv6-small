# Jawa PP-OCRv6 Small (`ARBO-TEAM/jawa-ppocrv6-small`)

Lightweight single-line Unicode Javanese script (Aksara Jawa, `U+A980`–`U+A9DF`) OCR recognition pipeline built on PaddleOCR `PP-OCRv6 Small` (`PPLCNetV4` small + `LightSVTR` + `CTCHead`), fine-tuned from [`medyas/arabic_PP-OCRv6_small_rec`](https://huggingface.co/medyas/arabic_PP-OCRv6_small_rec) and exported to a **12.14 MB ONNX** model.

- **Live Browser Demo (100% Client-Side WebAssembly):** [arbo-team.github.io/jawa-ppocrv6-small](https://arbo-team.github.io/jawa-ppocrv6-small/)
- **Direct FP32 ONNX Model (12.14 MB):** [`jawa_ppocrv6_small.onnx`](https://arbo-team.github.io/jawa-ppocrv6-small/assets/jawa_ppocrv6_small.onnx)
- **Hugging Face Repo:** [`arbo-team/jawa-ppocrv6-small`](https://huggingface.co/arbo-team/jawa-ppocrv6-small)

![Javanese OpenType Font Shaping Verification](sample_preview.png)

## v2 Real-World Generalization Results

v2 fixes the `latintojavanese` double-cecak bug (`0` double-cecak occurrences), achieves **89/89 (100%) Unicode Javanese dictionary coverage** (including Aksara Murda, Aksara Swara, Pa Cerek, Nga Lelet, Aksara Rekan, Pada punctuation, and Javanese digits), expands training to **18 verified OpenType Javanese fonts** plus **26,402 native Javanese Wikisource lines** across four visual domains (clean digital PDF, slanted calligraphy, outdoor light-on-dark signage, and scanned noisy documents), and trains at `640px` width with horizontal aspect-ratio augmentation (`x_scale=1.35` at inference to prevent CTC timestep starvation on tall stacked Javanese clusters).

Measured on four immutable held-out evaluation suites (`jawa_ppocrv6_small.onnx`, FP32, 12.14 MB, CPU ONNX Runtime):

| Suite | v1 Baseline (NED) | v2 Final (NED @ 1.35x) | Delta | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Real Noto Crops (`val_real_noto`, 30 lines) | 0.9938 | **0.9747** | -0.0191 | 20/30 exact, 7.1 ms/line |
| Unseen Held-Out Fonts & All 89 Chars (`unseen_fonts_89ch`, 40 lines) | 0.5163 | **0.7113** | **+0.1950** | 2 strictly unseen OpenType fonts |
| Unseen Calligraphic Print (`Sample UDHR Djoharuddin.png`) | 0.3137 | **0.4118** | **+0.0981** | 51-char slanted calligraphic line, 0 double-cecak |
| Real Outdoor Street & Govt Signs (`wikimedia_real_signs`, 5 photos) | 0.5606 | **0.8322** | **+0.2716** | Real Yogyakarta & Surakarta photos |
| **4-Suite Mean** | **0.5961** | **0.7325** | **+0.1364** | **12.14 MB ONNX, ~4–9 ms/line CPU** |

### Per-Sign Breakdown (Real Wikimedia Commons Photographs)

| Real Outdoor Sign | Ground Truth | v2 Prediction (`x_scale=1.35`) | NormED |
| :--- | :--- | :--- | :---: |
| Kalurahan Banyuraden (Yogyakarta) | `ꦥꦼꦩꦼꦫꦶꦤ꧀ꦠꦃꦏꦭꦸꦫꦃꦲꦤ꧀ꦧꦚꦸꦫꦢꦺꦤ꧀` | `ꦥꦼꦩꦼꦫꦶꦤ꧀ꦠꦃꦏꦭꦸꦫꦃꦲꦤ꧀ꦧꦚꦸꦫꦢꦺꦤ꧀` | **1.0000** |
| Kelurahan Baluwarti (Surakarta) | `꧋ꦏꦼꦭꦸꦫꦃꦲꦤ꧀ꦧꦭꦸꦮꦂꦠꦶ꧉` | `꧋ꦏꦼꦭꦸꦫꦃꦲꦤ꧀ꦧꦭꦸꦮꦶꦂꦠꦶ꧉` | **0.9474** |
| Pemerintah Kota Surakarta | `꧋ꦥꦼꦩꦼꦫꦶꦤ꧀ꦠꦃꦏꦺꦴꦠꦱꦸꦫꦏꦂꦠ` | `꧋ꦥꦼꦩꦼꦫꦶꦤ꧀ꦠꦃꦏꦺꦴꦠꦁꦱꦸꦫꦺꦏꦂꦠ` | **0.9130** |
| Kecamatan Pasar Kliwon (Surakarta) | `ꦏꦼꦕꦩꦠꦤ꧀ꦥꦱꦂꦏ꧀ꦭꦶꦮꦺꦴꦤ꧀` | `ꦏꦼꦕꦩꦠ꧀ꦠꦶꦂ꧀ꦥꦱꦂꦏ꧀ꦠꦶꦮꦂꦮꦺꦴꦤ꧀꧈` | **0.6800** |
| Jl. Brigjen Slamet Riyadi (white on green) | `ꦢꦭꦤ꧀ꦧꦿꦶꦒ꧀ꦗꦺꦤ꧀ꦱ꧀ꦭꦩꦼꦠ꧀ꦫꦶꦪꦢꦶ` | `ꦏꦤ꧀ꦠꦿꦁꦒ꧀ꦗꦺꦤ꧀ꦢꦱ꧀ꦭꦩꦼꦏ꧀ꦫꦶꦪ꧍ꦢ꧀ꦢꦀ꧂` | **0.6207** |

## Quickstart: Local One-Shot Pipeline

Requires Python 3.11 (or 3.10/3.12), `git`, and an NVIDIA GPU for training (`uv` recommended). Works natively on Windows and Linux without system `libraqm` DLLs via `uharfbuzz` + `freetype-py`.

```bash
python run.py setup
python run.py prep --fresh --num-samples 45000 --workers 4
python run.py train --epochs 16
python run.py export
python scripts/06_eval_real_world.py --x-scale 1.35
```

## Inference with ONNX Runtime (CPU, Dynamic Width)

Use dynamic aspect-preserving width with `x_scale=1.35` so tall stacked Javanese clusters (pasangan + sandhangan) receive enough CTC timesteps (`stride=8`):

```python
import cv2
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("jawa_ppocrv6_small.onnx", providers=["CPUExecutionProvider"])
chars = [l.rstrip("\r\n") for l in open("data/dict/jawa_dict.txt", encoding="utf-8") if l.rstrip("\r\n")]
vocab = ["<blank>"] + chars + [" "]

img = cv2.imread("line.jpg")
h, w = img.shape[:2]
x_scale = 1.35
resized_w = max(1, min(1384, int(np.ceil(48 * x_scale * (w / float(h))))))
pad_w = max(32, ((resized_w + 7) // 8) * 8)
resized = (cv2.resize(img, (resized_w, 48)).astype(np.float32) / 255.0 - 0.5) / 0.5
padded = np.zeros((48, pad_w, 3), dtype=np.float32)
padded[:, :resized_w, :] = resized
x = np.transpose(padded, (2, 0, 1))[None, ...]

logits = session.run(None, {session.get_inputs()[0].name: x})[0]
idxs = logits.argmax(axis=2)[0]
text = "".join(vocab[i] for k, i in enumerate(idxs) if i != 0 and (k == 0 or i != idxs[k - 1]))
print(text)
```

## Browser Demo (GitHub Pages)

The [`demo/`](demo/) folder contains a zero-build, 100% client-side WebAssembly OCR workbench (`onnxruntime-web`, single-threaded WASM, no server upload) deployed to [https://arbo-team.github.io/jawa-ppocrv6-small/](https://arbo-team.github.io/jawa-ppocrv6-small/). Features include drag-and-drop or clipboard image input, interactive single-line canvas cropping, configurable horizontal scaling (`x_scale=1.0`, `1.35`, `1.5`), NFC Unicode codepoint inspection, and Light/Dark themes.

To preview locally after running `python run.py export`:

```bash
mkdir -p demo/assets
cp output/onnx/jawa_ppocrv6_small.onnx demo/assets/
cp data/dict/jawa_dict.txt demo/assets/
python -m http.server 8000 --directory demo
```

## License

Apache 2.0. See [LICENSE](LICENSE).
