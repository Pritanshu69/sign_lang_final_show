# scripts/extract_keypoints.py
import json
import os
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import mediapipe as mp
import csv

# Config
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
VIDEOS_DIR = DATA_DIR / "videos"
NSLT_PATH = DATA_DIR / "nslt_100.json"
OUT_DIR = PROJECT_ROOT / "processed"
SEQ_LEN = 40  # T
MAX_HANDS = 2
LANDMARKS = 21
FEAT_PER_LM = 3  # x, y, z
FRAME_FEATURE_DIM = LANDMARKS * FEAT_PER_LM * MAX_HANDS  # 126

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)

OUT_DIR.mkdir(parents=True, exist_ok=True)

def get_keypoints_from_frame_bgr(frame_bgr):
    # returns 1D array of length FRAME_FEATURE_DIM
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)
    feat = []
    if res.multi_hand_landmarks:
        # sort by x coordinate of wrist (landmark 0) to maintain order
        hands_sorted = sorted(res.multi_hand_landmarks,
                              key=lambda h: h.landmark[0].x)
        for h in hands_sorted[:MAX_HANDS]:
            for lm in h.landmark:
                feat.extend([lm.x, lm.y, lm.z])
    # pad if fewer than MAX_HANDS
    if len(feat) < FRAME_FEATURE_DIM:
        feat += [0.0] * (FRAME_FEATURE_DIM - len(feat))
    return np.array(feat, dtype=np.float32)

def process_clip(video_path, start_frame, end_frame, seq_len=SEQ_LEN):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    # Convert start/end (nslt are 1-based). clamp
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # convert 1-based to 0-based
    s = max(0, int(start_frame - 1))
    e = min(total_frames - 1, int(end_frame - 1))
    frames_feats = []
    # seek to start frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, s)
    idx = s
    while idx <= e:
        ret, frame = cap.read()
        if not ret:
            break
        kp = get_keypoints_from_frame_bgr(frame)
        frames_feats.append(kp)
        idx += 1
    cap.release()
    if len(frames_feats) == 0:
        # return all zeros
        return np.zeros((seq_len, FRAME_FEATURE_DIM), dtype=np.float32)
    frames_feats = np.stack(frames_feats)  # (n_frames, feat_dim)
    n = frames_feats.shape[0]
    if n >= seq_len:
        # uniform sampling
        idxs = np.linspace(0, n - 1, seq_len).astype(int)
        seq = frames_feats[idxs]
    else:
        # pad with zeros
        pad = np.zeros((seq_len - n, FRAME_FEATURE_DIM), dtype=np.float32)
        seq = np.vstack([frames_feats, pad])
    return seq

def main():
    with open(NSLT_PATH, "r", encoding="utf-8") as f:
        nslt = json.load(f)
    video_meta = {}  # video_id -> meta dict including gloss_id, start, end, subset

    # First pass: collect mapping from video_id -> action triple
    for vid_id, meta in nslt.items():
        # meta example: { "subset": "train", "action": [77, 1, 55] }
        subset = meta.get("subset", "train")
        action = meta.get("action")
        if action is None or not isinstance(action, (list, tuple)) or len(action) < 3:
            continue
        gloss_id = int(action[0])
        frame_start = int(action[1])
        frame_end = int(action[2])
        video_meta[vid_id] = {
            "gloss_id": gloss_id,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "subset": subset
        }

    # Build gloss_id -> class idx mapping (compact 0..C-1)
    unique_gloss_ids = sorted({m["gloss_id"] for m in video_meta.values()})
    glossid_to_class = {g: i for i, g in enumerate(unique_gloss_ids)}
    print("Unique gloss ids found:", len(unique_gloss_ids))

    # Optional: if you have a separate gloss mapping (gloss_id->word) provide it here.
    # For now we'll name classes as "class_{gloss_id}".
    class_names = {glossid_to_class[g]: f"class_{g}" for g in unique_gloss_ids}

    labels_csv = OUT_DIR / "labels.csv"
    with open(labels_csv, "w", newline="", encoding="utf-8") as csvf:
        writer = csv.writer(csvf)
        writer.writerow(["video_id", "gloss_id", "class_idx", "class_name", "subset", "npy_path"])

        for vid_id, meta in tqdm(video_meta.items(), desc="Processing videos"):
            video_file = VIDEOS_DIR / f"{vid_id}.mp4"
            if not video_file.exists():
                # try uppercase
                video_file = VIDEOS_DIR / f"{vid_id}.MP4"
                if not video_file.exists():
                    # skip missing
                    continue
            seq = process_clip(video_file, meta["frame_start"], meta["frame_end"], seq_len=SEQ_LEN)
            out_path = OUT_DIR / f"{vid_id}.npy"
            np.save(out_path, seq)
            class_idx = glossid_to_class[meta["gloss_id"]]
            class_name = class_names[class_idx]
            writer.writerow([vid_id, meta["gloss_id"], class_idx, class_name, meta["subset"], str(out_path)])
    print("Saved sequences to", OUT_DIR)
    print("Labels CSV saved to", labels_csv)

if __name__ == "__main__":
    main()
