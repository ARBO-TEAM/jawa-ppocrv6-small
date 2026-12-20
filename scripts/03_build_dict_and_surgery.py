import argparse
from pathlib import Path
import paddle

ROOT = Path(__file__).resolve().parent.parent
DROP_HEAD_SUBSTRINGS = ("ctc_head.fc", "gtc_head", "nrtr_head")


def fetch_from_hf(repo_id: str, dest_dir: Path) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id)
    pdparams = [f for f in files if f.endswith(".pdparams")]
    if not pdparams:
        raise FileNotFoundError(f"No .pdparams file found in Hugging Face repo '{repo_id}'.")
    chosen = pdparams[0]
    print(f"[HF] Downloading {chosen} from {repo_id} ...")
    local_file = hf_hub_download(repo_id=repo_id, filename=chosen, local_dir=str(dest_dir))
    return Path(local_file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, default=str(ROOT / "pretrained" / "ppocrv6_small_rec.pdparams"))
    parser.add_argument("--hf-repo", type=str, default="medyas/arabic_PP-OCRv6_small_rec")
    parser.add_argument("--dst", type=str, default=str(ROOT / "output" / "jawa_init.pdparams"))
    args = parser.parse_args()

    src_path = Path(args.src)
    if not src_path.exists():
        if args.hf_repo:
            src_path = fetch_from_hf(args.hf_repo, ROOT / "pretrained")
        else:
            raise FileNotFoundError(f"Pretrained weights not found at {src_path}. Pass --src or --hf-repo.")

    state = paddle.load(str(src_path))
    clean_state = {}
    dropped_keys = []
    for k, v in state.items():
        if any(h in k for h in DROP_HEAD_SUBSTRINGS):
            dropped_keys.append(k)
        else:
            clean_state[k] = v

    dst_path = Path(args.dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    paddle.save(clean_state, str(dst_path))
    print(
        f"[OK] Kept {len(clean_state)} tensors, dropped {len(dropped_keys)} "
        f"(total {len(state)}) -> {dst_path}"
    )
    if dropped_keys:
        print(f"[INFO] Dropped keys ({len(dropped_keys)}): {', '.join(sorted(dropped_keys))}")


if __name__ == "__main__":
    main()
