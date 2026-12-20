# AGENTS.md — One-Shot & Safe Local Rules for CLI Agents

1. **Use `run.py`:** Use `python run.py all` (or `setup` / `prep` / `train` / `export`) instead of running scripts manually.
2. **Isolated `.venv` Only:** Never run global `pip install`. Always use `.venv`.
3. **No Destructive Commands:** Never run `rm -rf`, `del /s`, or touch files outside this project folder.
4. **Pretrained Weights:** If `pretrained/ppocrv6_small_rec.pdparams` is missing, pass `--hf-repo medyas/arabic_PP-OCRv6_small_rec` (or user-provided path via `--src`) so `03_build_dict_and_surgery.py` fetches it automatically.
5. **Resource Caps:** Keep `batch_size_per_card <= 64`, `num_workers <= 4`, `use_shared_memory: false`, `use_amp: true`, and synth render workers `<= 4`.
6. **Fail-Fast:** Abort immediately on `NaN` loss, CUDA OOM, or missing `libraqm` and report the exact log.
