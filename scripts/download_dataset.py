import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import shutil
import socket
import zipfile
import pandas as pd


def _prefer_ipv4() -> None:
    """Prefer IPv4 DNS resolution to avoid multi-minute IPv6 connect stalls on Windows."""
    orig_getaddrinfo = socket.getaddrinfo

    def ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = ipv4_getaddrinfo


def convert_kaggle_train_csv(target_dir: str, only_existing: bool = False) -> None:
    """Normalize Kaggle Nexar train.csv and extracted clips into SafeSight metadata.csv + videos/."""
    train_csv = os.path.join(target_dir, "train.csv")
    videos_dir = os.path.join(target_dir, "videos")
    os.makedirs(videos_dir, exist_ok=True)

    if not os.path.exists(train_csv):
        return

    df = pd.read_csv(train_csv, dtype={"id": str})
    rows = []

    for _, row in df.iterrows():
        vid_id = str(row["id"]).strip()
        vid_file = vid_id if vid_id.endswith(".mp4") else f"{vid_id}.mp4"
        dst = os.path.join(videos_dir, vid_file)

        # Move/locate extracted video into data/raw/nexar/videos/
        for candidate in [
            os.path.join(videos_dir, "train", vid_file),
            os.path.join(target_dir, "train", vid_file),
            os.path.join(target_dir, "train", "positive", vid_file),
            os.path.join(target_dir, "train", "negative", vid_file),
        ]:
            if os.path.exists(candidate) and not os.path.exists(dst):
                shutil.move(candidate, dst)
                break

        if only_existing and not os.path.exists(dst):
            continue

        label = int(row.get("target", row.get("label", 0)))
        incident_time = float(row["time_of_event"]) if pd.notna(row.get("time_of_event")) else 0.0
        rows.append({
            "id": vid_id,
            "video_name": vid_file,
            "label": label,
            "incident_time": incident_time,
            "camera_type": "dashcam_720p",
            "split": "train",
        })

    # Assign balanced train / val / test splits across the resulting dataset
    pos_idx, neg_idx = 0, 0
    for r in rows:
        if r["label"] == 1:
            r["split"] = "val" if pos_idx % 5 == 3 else ("test" if pos_idx % 5 == 4 else "train")
            pos_idx += 1
        else:
            r["split"] = "val" if neg_idx % 5 == 3 else ("test" if neg_idx % 5 == 4 else "train")
            neg_idx += 1

    out_csv = os.path.join(target_dir, "metadata.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[OK] Wrote {len(rows)} Kaggle entries into {out_csv}")


def download_nexar_from_kaggle(target_dir: str, competition: str, limit: int = 0) -> int:
    """Download Nexar competition data from Kaggle (full archive or balanced --limit subset)."""
    _prefer_ipv4()
    os.makedirs(target_dir, exist_ok=True)
    videos_dir = os.path.join(target_dir, "videos")
    os.makedirs(videos_dir, exist_ok=True)

    kaggle_json = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    has_env = bool(
        (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        or os.environ.get("KAGGLE_API_TOKEN")
    )
    if not os.path.exists(kaggle_json) and not has_env:
        print("[BLOCKED] Kaggle API credentials not found.")
        return 1

    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()

    if limit and limit > 0:
        train_csv = os.path.join(target_dir, "train.csv")
        if not os.path.exists(train_csv):
            print("[START] Downloading train.csv...")
            api.competition_download_file(competition, "train.csv", path=target_dir, quiet=False)

        df = pd.read_csv(train_csv, dtype={"id": str})
        half = max(1, limit // 2)
        pos_df = df[df["target"] == 1].head(half)
        neg_df = df[df["target"] == 0].head(limit - len(pos_df))
        subset = pd.concat([pos_df, neg_df], ignore_index=True)

        print(f"[START] Downloading {len(subset)} balanced clips ({len(pos_df)} collision/near-miss, {len(neg_df)} normal)...")
        for i, row in subset.iterrows():
            vid_id = str(row["id"]).strip()
            vid_file = f"{vid_id}.mp4"
            dst = os.path.join(videos_dir, vid_file)
            if os.path.exists(dst):
                print(f"  [SKIP] {vid_file} already exists")
                continue
            remote_file = f"train/{vid_file}"
            print(f"  [{i+1}/{len(subset)}] Downloading {remote_file}...")
            api.competition_download_file(competition, remote_file, path=videos_dir, quiet=True)
            zip_file = dst + ".zip"
            if os.path.exists(zip_file):
                with zipfile.ZipFile(zip_file, "r") as zf:
                    zf.extractall(videos_dir)
                os.remove(zip_file)

        convert_kaggle_train_csv(target_dir, only_existing=True)
        return 0

    print(f"[START] Downloading full Kaggle competition archive '{competition}' into {target_dir}...")
    api.competition_download_files(competition, path=target_dir, quiet=False)
    zip_path = os.path.join(target_dir, f"{competition}.zip")
    if os.path.exists(zip_path):
        print(f"[EXTRACT] Unzipping {zip_path}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)

    convert_kaggle_train_csv(target_dir, only_existing=False)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and prepare Kaggle Nexar dataset for SafeSight")
    parser.add_argument("--competition", type=str, default="nexar-collision-prediction")
    parser.add_argument("--target-dir", type=str, default="data/raw/nexar")
    parser.add_argument("--limit", type=int, default=0, help="Download a balanced subset of N clips (0 = full dataset)")
    parser.add_argument("--convert-only", action="store_true", help="Convert an already extracted Kaggle download in target-dir")
    args = parser.parse_args()

    if args.convert_only:
        convert_kaggle_train_csv(args.target_dir, only_existing=True)
        sys.exit(0)
    sys.exit(download_nexar_from_kaggle(args.target_dir, args.competition, limit=args.limit))
