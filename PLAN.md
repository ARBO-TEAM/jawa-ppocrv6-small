# PLAN.md — Jawa-PP-OCRv6-Small (All-in-One v4)

## 1. Resource & Speed Profile
- **Default Run:** 10,000 synthetic lines (parallel rendered in ~1–2 min) + 5x real data | 12 epochs | AMP FP16
- **Total Time:** ~35–50 minutes on RTX 5060 Ti 16 GB (or ~5–8 min with `--num-samples 2000 --epochs 3`)
- **Footprint:** ~3–5 GB VRAM, ~4–6 GB RAM, < 2 GB disk
- **Target Output:** ~12 MB (ONNX FP32) / ~5 MB (ONNX INT8)

## 2. Execution Modes
- **One-Shot (`python run.py all`):** Runs `setup` -> `prep` -> `train` -> `export` automatically. Auto-clones `PaddleOCR` (`--depth 1`) if not present locally.
- **Step-by-Step:** `setup` -> inspect `output/font_check.png` -> `prep` -> `train` -> `export`.
- **Cloud Offload:** Upload `notebooks/train_jawa_ppocrv6_colab_kaggle.ipynb` to Colab/Kaggle and click Run All.
