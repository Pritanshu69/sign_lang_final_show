# scripts/train_model.py
import os
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, utils
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"
SEQ_LEN = 40
FEAT_DIM = 126  # must match extract_keypoints.py
BATCH_SIZE = 32
EPOCHS = 50
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

def load_labels(csv_path):
    df = pd.read_csv(csv_path)
    # use only rows that exist
    df = df[df['npy_path'].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    return df

def make_dataset(df, subset, batch_size=BATCH_SIZE, shuffle=True, augment=False):
    df_sub = df[df['subset'] == subset].reset_index(drop=True)
    X_paths = df_sub['npy_path'].tolist()
    y = df_sub['class_idx'].values
    num_classes = df['class_idx'].nunique()

    def gen():
        for p, label in zip(X_paths, y):
            arr = np.load(p)
            # optional augmentation
            if augment:
                arr = augment_sequence(arr)
            yield arr.astype(np.float32), utils.to_categorical(label, num_classes)

    ds = tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(SEQ_LEN, FEAT_DIM), dtype=tf.float32),
            tf.TensorSpec(shape=(num_classes,), dtype=tf.float32),
        )
    )
    if shuffle:
        ds = ds.shuffle(buffer_size=2000)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, num_classes

def augment_sequence(arr):
    # simple augmentations: jitter noise and random time shift
    arr = arr.copy()
    # jitter
    noise = np.random.normal(scale=0.005, size=arr.shape).astype(np.float32)
    arr = arr + noise
    # small random temporal shift (roll)
    shift = np.random.randint(-2, 3)
    if shift > 0:
        arr = np.vstack([arr[shift:], np.zeros((shift, arr.shape[1]), dtype=np.float32)])
    elif shift < 0:
        arr = np.vstack([np.zeros((-shift, arr.shape[1]), dtype=np.float32), arr[:shift]])
    return arr

def build_model(seq_len=SEQ_LEN, feat_dim=FEAT_DIM, num_classes=100):
    inp = layers.Input((seq_len, feat_dim))
    x = layers.LayerNormalization()(inp)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs=inp, outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model

def main():
    csv_path = PROCESSED / "labels.csv"
    df = load_labels(csv_path)
    # Use official splits in 'subset' column. If 'val' is missing, we create one.
    if 'val' not in df['subset'].unique():
        # fallback: train/val split
        train_df, val_df = train_test_split(df, test_size=0.1, stratify=df['class_idx'], random_state=42)
    else:
        train_df = df[df['subset'] == 'train'].reset_index(drop=True)
        val_df = df[df['subset'] == 'val'].reset_index(drop=True)

    test_df = df[df['subset'] == 'test'].reset_index(drop=True) if 'test' in df['subset'].unique() else None

    # For generator convenience write temporary csvs
    train_df.to_csv(PROCESSED / "train_temp.csv", index=False)
    val_df.to_csv(PROCESSED / "val_temp.csv", index=False)

    # Build datasets
    train_ds, num_classes = make_dataset(train_df, subset="train", batch_size=BATCH_SIZE, shuffle=True, augment=True)
    val_ds, _ = make_dataset(val_df, subset="val", batch_size=BATCH_SIZE, shuffle=False, augment=False)

    # Compute class weights
    y_train = train_df['class_idx'].values
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights = {i: float(w) for i, w in enumerate(cw)}

    model = build_model(num_classes=num_classes)
    model.summary()

    ckpt = callbacks.ModelCheckpoint(str(MODELS_DIR / "asl_lstm.h5"), monitor="val_accuracy",
                                     save_best_only=True, mode="max", verbose=1)
    early = callbacks.EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True, mode="max", verbose=1)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1, min_lr=1e-6)
    tb = callbacks.TensorBoard(log_dir=str(LOG_DIR), histogram_freq=0)

    history = model.fit(train_ds,
                        epochs=EPOCHS,
                        validation_data=val_ds,
                        callbacks=[ckpt, early, reduce_lr, tb],
                        class_weight=class_weights)

    # Save final model
    model.save(MODELS_DIR / "asl_lstm_final.h5")
    print("Training complete. Best model saved to models/asl_lstm.h5")

if __name__ == "__main__":
    main()
