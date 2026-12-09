import os
import gc
import argparse
import sys
import numpy as np
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

from sound_time_machine.model_creation.decade_cnn import build_scalable_decade_cnn
from sound_time_machine.data_load.filter import get_train_ids_from_local
from sound_time_machine.data_load.cloud import get_train_ids_from_cloud, load_mp3_from_ids_gcs
from sound_time_machine.data_load.local import load_target, load_mp3_from_ids
from sound_time_machine.data_preprocessing.preprocessing import (
    target_encoding,
    manage_signals_file_sizes,
    signal_to_mel_spectrogram
)
from sound_time_machine.params import SAFE_DECADES, MODEL_PATH

class TeeLogger:
    """Duplique les sorties console (print et erreurs) vers un fichier log en temps réel."""
    def __init__(self, log_filepath: str):
        self.terminal = sys.stdout
        self.log_file = open(log_filepath, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()  # Écrit immédiatement sur le disque (crucial si crash)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

def split_songs_into_5s_chunks(signals: list, labels: np.ndarray, sr: int = 22050, n_chunks: int = 5):
    """Découpe chaque chanson de 30s en n_chunks extraits de 5s."""
    chunk_size = sr * 5  # 110 250 échantillons pour 5s
    X_chunks = []
    y_chunks = []

    for signal, label in zip(signals, labels):
        for i in range(n_chunks):
            start = i * chunk_size
            end = start + chunk_size
            if len(signal) >= end:
                X_chunks.append(signal[start:end])
                y_chunks.append(label)

    return X_chunks, np.array(y_chunks)


def prepare_spectrograms(signals_5s: list) -> np.ndarray:
    """Transforme les extraits audio 5s en Mel-Spectrogrammes normalisés [0, 1]."""
    specs = np.array([signal_to_mel_spectrogram(x) for x in signals_5s], dtype=np.float32)
    specs_scaled = (specs - (-80.0)) / (0.0 - (-80.0) + 1e-8)
    return np.expand_dims(specs_scaled, axis=-1)

def prepare_spectrograms_std(signals_5s: list) -> np.ndarray:
    specs = np.array([signal_to_mel_spectrogram(x) for x in signals_5s], dtype=np.float32)
    # Normalisation par échantillon (mean=0, std=1)
    mean = np.mean(specs, axis=(1, 2), keepdims=True)
    std = np.std(specs, axis=(1, 2), keepdims=True) + 1e-8
    specs_scaled = (specs - mean) / std
    return np.expand_dims(specs_scaled, axis=-1)


def save_learning_curves(history, save_path: str):
    """Sauvegarde les courbes d'entraînement en PNG sur la VM."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['loss'], label='Train Loss')
    if 'val_loss' in history.history:
        ax1.plot(history.history['val_loss'], label='Val Loss')
    ax1.set_title('Évolution de la Loss')
    ax1.set_xlabel('Époques')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history.history['accuracy'], label='Train Accuracy')
    if 'val_accuracy' in history.history:
        ax2.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax2.set_title("Évolution de l'Accuracy")
    ax2.set_xlabel('Époques')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Graphique sauvegardé : {save_path}")


def main(count: int, epochs: int, batch_size: int, model_name: str, local: bool = True):
    checkpoint_dir = os.path.join(MODEL_PATH, "decade", "checkpoints", model_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    log_path = os.path.join(checkpoint_dir, f"{model_name}.log")
    logger = TeeLogger(log_path)
    sys.stdout = logger
    sys.stderr = logger

    print(f"=== Lancement de {model_name} (count={count}) ===")
    print("GPUs détectés :", tf.config.list_physical_devices('GPU'))

    # 1. Récupération des IDs
    if local:
        print(f"IDs récupération from local data")
        train_ids = get_train_ids_from_local(count=count, categories=SAFE_DECADES, target="decade")
    else:
        print(f"IDs récupération from cloud data")
        train_ids = get_train_ids_from_cloud(count=count, categories=SAFE_DECADES, target="decade")
    print(f"IDs récupérés : {len(train_ids)} (uniques : {len(set(train_ids))})")

    # 2. Chargement des MP3 et des cibles
    if local:
        X_train_mp3, X_tr_ids = load_mp3_from_ids(
            ids=train_ids, max_seconds=30, sampling_rate=22050, on_5s=False
        )
    else:
        X_train_mp3, X_tr_ids = load_mp3_from_ids_gcs(
            ids=train_ids, max_seconds=30, sampling_rate=22050, on_5s=False
        )
    y_train = load_target(X_tr_ids, "decade")
    print("\nRépartition initiale des classes :")
    print(y_train["decade"].value_counts())

    # 3. Nettoyage des tailles de signaux
    X_train_sized, y_train_sized = manage_signals_file_sizes(X_train_mp3, y=y_train)
    del X_train_mp3  # Libération immédiate de la mémoire
    gc.collect()

    print(f"Chansons valides après filtrage : {len(X_train_sized)}")

    # 4. Encodage One-Hot de la cible
    y_train_encoded = target_encoding(y=y_train_sized, target="decade", filter_safe=True)
    y_train_encoded = np.array(y_train_encoded)

    # 5. Séparation Train / Validation au niveau des chansons entières (30s)
    X_songs_train, X_songs_val, y_songs_train, y_songs_val = train_test_split(
        X_train_sized,
        y_train_encoded,
        test_size=0.2,
        stratify=y_train_encoded,
        random_state=42
    )
    del X_train_sized
    gc.collect()

    # 6. Découpage en extraits de 5s
    X_tr_5s, y_train_train = split_songs_into_5s_chunks(X_songs_train, y_songs_train)
    X_val_5s, y_val = split_songs_into_5s_chunks(X_songs_val, y_songs_val)
    del X_songs_train, X_songs_val
    gc.collect()

    print(f"Extraits train : {len(X_tr_5s)} | Extraits val : {len(X_val_5s)}")

    # 7. Transformation en Mel-Spectrogrammes + Scaling
    print("Calcul des mel-spectrogrammes...")
    X_train_train = prepare_spectrograms_std(X_tr_5s)
    X_val = prepare_spectrograms_std(X_val_5s)
    del X_tr_5s, X_val_5s
    gc.collect()

    print("Shapes finales :", X_train_train.shape, y_train_train.shape, X_val.shape, y_val.shape)

    # 8. Calcul des class_weights
    y_train_indices = np.argmax(y_train_train, axis=1)
    weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_indices),
        y=y_train_indices
    )
    class_weights = dict(enumerate(weights))
    print("Class weights :", class_weights)

    # 9. Construction du modèle
    model = build_scalable_decade_cnn(input_shape=(128, 216, 1))
    model.summary()

    # 10. Callbacks et entraînement
    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, f"{model_name}_{{epoch:02d}}.keras"),
            save_best_only=False,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, f"best_{model_name}.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]

    history = model.fit(
        X_train_train, y_train_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weights
    )

    # 11. Évaluation sur la validation et sauvegarde
    print("\n=== Évaluation sur le jeu de validation ===")
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Val Loss: {val_loss:.4f} | Val Accuracy: {val_acc:.4f}")

    y_pred_probs = model.predict(X_val, verbose=0)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true_classes = np.argmax(y_val, axis=1)

    print("\nRapport de classification (Validation) :")
    print(classification_report(y_true_classes, y_pred_classes, target_names=[str(d) for d in sorted(SAFE_DECADES)]))

    # Sauvegarde du modèle final et des courbes
    final_model_path = os.path.join(checkpoint_dir, f"{model_name}_final.joblib")
    joblib.dump(model, final_model_path)
    print(f"Modèle sauvegardé : {final_model_path}")

    plot_path = os.path.join(checkpoint_dir, f"{model_name}_curves.png")
    save_learning_curves(history, plot_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement du modèle de décennies")
    parser.add_argument("--count", type=int, default=500, help="Nombre de chansons à charger")
    parser.add_argument("--epochs", type=int, default=20, help="Nombre d'époques")
    parser.add_argument("--batch_size", type=int, default=32, help="Taille des batchs")
    parser.add_argument("--model_name", type=str, default="default_model_name", help="Nom du modèle")
    parser.add_argument("--local", action="store_true", help="Utiliser les données locales au lieu du cloud")

    args = parser.parse_args()

    if args.model_name == "default_model_name":
        args.model_name = f"cnn_5s_safe_cat_decades_{args.count}_{args.epochs}ep_{args.batch_size}bs"

    main(
        count=args.count,
        epochs=args.epochs,
        batch_size=args.batch_size,
        model_name=args.model_name,
        local=args.local
    )
