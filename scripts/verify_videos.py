# scripts/verify_videos.py
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
VIDEOS_DIR = DATA_DIR / "videos"
NSLT_PATH = DATA_DIR / "nslt_100.json"

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    print("Project root:", PROJECT_ROOT)
    print("Checking nslt file:", NSLT_PATH)
    if not NSLT_PATH.exists():
        print("ERROR: nslt_100.json not found at", NSLT_PATH)
        return

    nslt = load_json(NSLT_PATH)
    print("Entries in nslt json:", len(nslt))
    missing = []
    total = 0
    for vid_id, meta in nslt.items():
        total += 1
        # expected filename
        candidates = [VIDEOS_DIR / f"{vid_id}.mp4",
                      VIDEOS_DIR / f"{vid_id}.MP4"]
        if not any(p.exists() for p in candidates):
            missing.append(vid_id)

    print(f"Total referenced video_ids: {total}")
    print(f"Found videos: {total - len(missing)}")
    print(f"Missing videos: {len(missing)}")
    if missing:
        print("Sample missing ids (up to 20):")
        for m in missing[:20]:
            print(" ", m)
        missing_file = PROJECT_ROOT / "processed" / "missing_videos.txt"
        with open(missing_file, "w") as f:
            f.write("\n".join(missing))
        print("Missing ids saved to", missing_file)

if __name__ == "__main__":
    main()
