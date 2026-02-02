# scripts/real_time.py
import cv2
import numpy as np
from pathlib import Path
import mediapipe as mp
import tensorflow as tf
import pandas as pd
from collections import deque, Counter
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
SEQ_LEN = 40
FEAT_DIM = 126

# MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode = False,
    max_num_hands = 2,
    min_detection_confidence = 0.5,
    min_tracking_confidence = 0.5
)

# Load model and labels
model = tf.keras.models.load_model(MODELS_DIR / "asl_lstm.h5")
labels_df = pd.read_csv(PROCESSED / "labels.csv")
class_map = labels_df[['class_idx','class_name']].drop_duplicates().set_index('class_idx')['class_name'].to_dict()

# Drawing spec (simple, clean red skeleton)
DRAW_LANDMARK  = mp_draw.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=3)
DRAW_CONNECTION = mp_draw.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=2)

def extract_feature(frame):
    """Return 126-d feature or None if no hands detected."""
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)

    if not res.multi_hand_landmarks:
        return None, res

    feat = []
    hands_sorted = sorted(res.multi_hand_landmarks, key=lambda h: h.landmark[0].x)

    for h in hands_sorted[:2]:
        for lm in h.landmark:
            feat.extend([lm.x, lm.y, lm.z])

    if len(feat) < FEAT_DIM:
        feat += [0.0] * (FEAT_DIM - len(feat))

    return np.array(feat, dtype=np.float32), res


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    buffer = deque(maxlen=SEQ_LEN)
    vote_buf = deque(maxlen=5)
    ema_probs = None
    fps_prev = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        feat, res = extract_feature(frame)

        # Draw skeleton if present
        if res and res.multi_hand_landmarks:
            for h in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, 
                    h, 
                    mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec = DRAW_LANDMARK,
                    connection_drawing_spec = DRAW_CONNECTION
                )

        # No hands detected → show message
        if feat is None:
            buffer.clear()
            vote_buf.clear()
            ema_probs = None

            cv2.putText(frame, "No hands detected", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)
            cv2.imshow("ASL Live", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Add feature to buffer
        buffer.append(feat)

        # Need full buffer before predicting
        if len(buffer) < SEQ_LEN:
            cv2.putText(frame, "Collecting frames...", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200,200,0), 2)
            cv2.imshow("ASL Live", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Predict
        arr = np.stack(buffer)[None, ...]
        probs = model.predict(arr, verbose=0)[0]

        # Light EMA smoothing
        if ema_probs is None:
            ema_probs = probs
        else:
            ema_probs = 0.6 * ema_probs + 0.4 * probs

        top_idx = int(np.argmax(ema_probs))
        vote_buf.append(top_idx)

        # Majority vote to keep stable
        final_idx = Counter(vote_buf).most_common(1)[0][0]
        final_name = class_map.get(final_idx, "Unknown")
        confidence = float(ema_probs[final_idx])

        display = f"{final_name} ({confidence:.2f})"

        # FPS calculation
        fps = 1.0 / (time.time() - fps_prev + 1e-8)
        fps_prev = time.time()

        # Overlay prediction
        cv2.putText(frame, f"FPS:{fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.putText(frame, display, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)

        cv2.imshow("ASL Live", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
