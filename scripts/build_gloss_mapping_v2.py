# scripts/build_gloss_mapping_v2.py
import json
from pathlib import Path
import csv
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED = PROJECT_ROOT / "processed"

WLASL_PATH = DATA_DIR / "WLASL_v0.3.json"
NSLT100_PATH = DATA_DIR / "nslt_100.json"
LABELS_CSV = PROCESSED / "labels.csv"
CLASS_MAP_JSON = PROCESSED / "class_map.json"

def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def extract_video_to_word_from_wlasl(wlasl):
    """
    Returns dict: video_id (string) -> gloss_word (string)
    Works for a few common WLASL formats:
      - list of entries with 'gloss' and 'instances'
      - dict keyed by gloss_id or gloss word with an 'instances' list
    """
    video_to_word = {}
    if isinstance(wlasl, list):
        for entry in wlasl:
            # try common keys for the gloss word
            gloss_word = entry.get("gloss") or entry.get("word") or entry.get("label") or entry.get("gloss_word")
            # find instances list
            instances = entry.get("instances") or entry.get("videos") or entry.get("instances_list")
            if instances and isinstance(instances, list):
                for inst in instances:
                    # instance might be a dict or a string id
                    if isinstance(inst, dict):
                        vid = inst.get("video_id") or inst.get("videoId") or inst.get("id")
                    else:
                        vid = str(inst)
                    if vid:
                        video_to_word[str(vid).zfill(5)] = gloss_word or gloss_word or gloss_word or gloss_word or gloss_word or gloss_word or gloss_word
    elif isinstance(wlasl, dict):
        # entries keyed by gloss_id or gloss_word
        for k, entry in wlasl.items():
            # if entry is a dict use its 'gloss' etc
            if isinstance(entry, dict):
                gloss_word = entry.get("gloss") or entry.get("word") or entry.get("label") or k
                instances = entry.get("instances") or entry.get("videos") or entry.get("instances_list")
                if instances and isinstance(instances, list):
                    for inst in instances:
                        if isinstance(inst, dict):
                            vid = inst.get("video_id") or inst.get("videoId") or inst.get("id")
                        else:
                            vid = str(inst)
                        if vid:
                            video_to_word[str(vid).zfill(5)] = gloss_word
            else:
                # entry might be a string (rare)
                pass
    return video_to_word

def main():
    if not WLASL_PATH.exists():
        print("WLASL_v0.3.json not found at:", WLASL_PATH)
        print("Place the file at that path or update the script paths.")
        return
    if not NSLT100_PATH.exists():
        print("nslt_100.json not found at:", NSLT100_PATH)
        return
    if not LABELS_CSV.exists():
        print("labels.csv not found at:", LABELS_CSV)
        return

    print("Loading WLASL_v0.3.json (this may be large)...")
    try:
        wlasl = load_json(WLASL_PATH)
    except Exception as e:
        print("Failed to load WLASL_v0.3.json:", e)
        return

    print("Extracting video_id -> word mapping from WLASL file...")
    video_to_word = extract_video_to_word_from_wlasl(wlasl)
    print("Found video->word mappings for", len(video_to_word), "video ids (sample up to 10):")
    for i, (vid, w) in enumerate(list(video_to_word.items())[:10]):
        print(" ", vid, "->", w)
    if len(video_to_word) == 0:
        print("Could not find instances lists inside the WLASL file. The file might have a different layout.")
        print("Please paste a small snippet (2-5 entries) of your WLASL_v0.3.json here, or upload the file.")
        return

    print("Loading nslt_100.json to map video_id -> gloss_id ...")
    nslt = load_json(NSLT100_PATH)

    # nslt is a dict keyed by video_id as you showed earlier
    # Build mapping: video_id -> gloss_id
    vid_to_glossid = {}
    for vid_id, meta in nslt.items():
        action = meta.get("action")
        if action and isinstance(action, (list, tuple)) and len(action) >= 1:
            try:
                gid = int(action[0])
                vid_to_glossid[str(vid_id).zfill(5)] = gid
            except:
                pass

    print("nslt video ids found:", len(vid_to_glossid))

    # Now build gloss_id -> word using video ids present in both
    glossid_to_word = {}
    missing_vids = 0
    for vid, gid in vid_to_glossid.items():
        if vid in video_to_word and video_to_word[vid]:
            glossid_to_word[gid] = video_to_word[vid]
        else:
            missing_vids += 1

    print("Built gloss_id -> word for", len(glossid_to_word), "gloss ids.")
    if missing_vids > 0:
        print(f"{missing_vids} nslt video_ids did not have a match in WLASL instances mapping (expected if some videos are missing).")

    if len(glossid_to_word) == 0:
        print("No mapping built. Please either (A) upload a small snippet of your WLASL_v0.3.json here, or (B) paste a few entries.")
        return

    # Update labels.csv
    print("Updating processed/labels.csv ...")
    rows = []
    with open(LABELS_CSV, "r", newline="", encoding="utf-8") as f:
        import csv as _csv
        reader = _csv.DictReader(f)
        for r in reader:
            gid = int(r["gloss_id"])
            if gid in glossid_to_word:
                r["class_name"] = glossid_to_word[gid]
            # else leave existing class_name
            rows.append(r)

    backup = PROCESSED / "labels_backup_v2.csv"
    LABELS_CSV.rename(backup)
    print("Backed up old labels.csv to", backup)

    fieldnames = ["video_id", "gloss_id", "class_idx", "class_name", "subset", "npy_path"]
    with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        import csv as _csv
        writer = _csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    # Save class_idx -> class_name mapping
    class_idx_map = {}
    for r in rows:
        class_idx_map[int(r["class_idx"])] = r["class_name"]
    with open(CLASS_MAP_JSON, "w", encoding="utf-8") as f:
        json.dump(class_idx_map, f, ensure_ascii=False, indent=2)

    print("Updated labels.csv and wrote class_map.json:", CLASS_MAP_JSON)
    print("Done. Now re-run scripts/real_time.py to see words instead of class_* names.")

if __name__ == "__main__":
    main()
