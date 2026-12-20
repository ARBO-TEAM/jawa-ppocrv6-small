# Jawa PP-OCRv6 Small (`ARBO-TEAM/jawa-ppocrv6-small`)

Lightweight single-line Unicode Javanese script (Aksara Jawa, `U+A980`–`U+A9DF`) OCR recognition pipeline built on PaddleOCR `PP-OCRv6 Small` (`PPLCNetV4` small + `LightSVTR` + `CTCHead`), fine-tuned from [`medyas/arabic_PP-OCRv6_small_rec`](https://huggingface.co/medyas/arabic_PP-OCRv6_small_rec) and exported to a **12.14 MB ONNX** model.

- **Pretrained Weights & ONNX Model:** [`arbo-team/jawa-ppocrv6-small`](https://huggingface.co/arbo-team/jawa-ppocrv6-small)

![Javanese OpenType Font Shaping Verification](sample_preview.png)

## Measured Results

Trained for 12 epochs (AMP FP16, 3m 47s on an RTX 5060 Ti 16 GB, peak 2.68 GB VRAM) on 10,000 HarfBuzz-shaped synthetic Javanese lines (from Javanese Wikipedia transliterated via `latintojavanese` and rendered with Noto Sans Javanese + Tuladha Jejeg OT) plus 5x oversampled real crops from [`setilanaji/aksara-jawa-ocr`](https://huggingface.co/datasets/setilanaji/aksara-jawa-ocr).

Evaluated on 30 unseen held-out real Javanese validation crops:

| Model | File Size | Avg CPU Latency | Exact-Line Accuracy | Normalized Edit Distance |
| :--- | :---: | :---: | :---: | :---: |
| `jawa_ppocrv6_small.onnx` (FP32, recommended) | 12.14 MB | 5.02 ms/line | **29/30 (96.67%)** | **0.9958** |
| `jawa_ppocrv6_small_int8.onnx` (Dynamic INT8) | 12.23 MB | 8.74 ms/line | 19/30 (63.33%) | 0.9124 |

> Dynamic INT8 quantization in ONNX Runtime only quantizes `MatMul`/`Gemm` ops and leaves `PPLCNetV4` convolutions in FP32, so the FP32 model is both smaller, faster on CPU, and substantially more accurate.

## Quickstart: Local One-Shot Pipeline

Requires Python 3.11 (or 3.10/3.12), `git`, and an NVIDIA GPU for training (`uv` recommended). Works natively on Windows and Linux without system `libraqm` DLLs via `uharfbuzz` + `freetype-py`.

```bash
# Full end-to-end run: venv setup, preflight, fonts, real crop extraction,
# weight surgery, 10k synthetic lines, 12-epoch AMP FP16 training, and ONNX export
python run.py all
```

### Step-by-Step Commands

```bash
python run.py setup                                 # .venv + CUDA 12.9 PaddlePaddle + fonts + real crops
python run.py prep --num-samples 10000 --workers 4  # weight surgery + parallel HarfBuzz synth rendering
python run.py train --epochs 12                     # AMP FP16 GPU training
python run.py export                                # Paddle 3.1.1 PIR -> ONNX opset 14 + CPU benchmark
```

Fast smoke test (~1 minute after setup):

```bash
python run.py all --num-samples 2000 --epochs 3
```

## Inference with ONNX Runtime (CPU)

```python
import cv2
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("jawa_ppocrv6_small.onnx", providers=["CPUExecutionProvider"])
chars = [l.rstrip("\r\n") for l in open("data/dict/jawa_dict.txt", encoding="utf-8") if l.rstrip("\r\n")]
vocab = ["<blank>"] + chars + [" "]

img = cv2.imread("line.jpg")
h, w = img.shape[:2]
resized_w = max(1, min(320, int(np.ceil(48 * (w / float(h))))))
resized = (cv2.resize(img, (resized_w, 48)).astype(np.float32) / 255.0 - 0.5) / 0.5
padded = np.zeros((48, 320, 3), dtype=np.float32)
padded[:, :resized_w, :] = resized
x = np.transpose(padded, (2, 0, 1))[None, ...]

logits = session.run(None, {session.get_inputs()[0].name: x})[0]
idxs = logits.argmax(axis=2)[0]
text = "".join(vocab[i] for k, i in enumerate(idxs) if i != 0 and (k == 0 or i != idxs[k - 1]))
print(text)
```

## License

Apache 2.0. See [LICENSE](LICENSE).
