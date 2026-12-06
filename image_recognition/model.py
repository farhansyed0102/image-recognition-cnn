import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import tensorflow as tf
from PIL import Image


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_URL = "https://github.com/OlafenwaMoses/IdenProf/releases/download/v1.0/idenprof-jpg.zip"
DATASET_DIR = BASE_DIR / "data" / "idenprof"
MODEL_PATH = BASE_DIR / "model" / "idenprof_resnet50.keras"
CLASS_NAMES = (
    "chef",
    "doctor",
    "engineer",
    "farmer",
    "firefighter",
    "judge",
    "mechanic",
    "pilot",
    "police",
    "waiter",
)


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: Dict[str, float]
    processed_image: Image.Image

    @property
    def confidence_percent(self) -> str:
        return f"{self.confidence:.1%}"

    @property
    def top_three_percent(self):
        ranked = sorted(self.probabilities.items(), key=lambda item: item[1], reverse=True)[:3]
        return [(name, f"{probability:.1%}") for name, probability in ranked]


def download_idenprof() -> None:
    if (DATASET_DIR / "train").is_dir() and (DATASET_DIR / "test").is_dir():
        return
    zip_path = BASE_DIR / "data" / "raw" / "idenprof-jpg.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.is_file():
        with requests.get(DATASET_URL, stream=True, timeout=300) as response:
            response.raise_for_status()
            with zip_path.open("wb") as output:
                shutil.copyfileobj(response.raw, output)
    with ZipFile(zip_path) as archive:
        archive.extractall(BASE_DIR / "data")


def create_datasets(batch_size: int = 32):
    download_idenprof()
    train = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR / "train",
        labels="inferred",
        label_mode="categorical",
        class_names=list(CLASS_NAMES),
        image_size=(224, 224),
        batch_size=batch_size,
        shuffle=True,
    )
    test = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR / "test",
        labels="inferred",
        label_mode="categorical",
        class_names=list(CLASS_NAMES),
        image_size=(224, 224),
        batch_size=batch_size,
        shuffle=False,
    )
    return train, test


def build_model() -> tf.keras.Sequential:
    base_model = tf.keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
        pooling="avg",
    )
    base_model.trainable = False
    return tf.keras.Sequential(
        [
            tf.keras.Input(shape=(224, 224, 3)),
            tf.keras.layers.RandomFlip("horizontal"),
            base_model,
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax"),
        ]
    )


def preprocess_image(image: Image.Image) -> Tuple[np.ndarray, Image.Image]:
    processed = image.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
    array = np.asarray(processed, dtype=np.float32)
    array = np.expand_dims(array, axis=0)
    return tf.keras.applications.resnet50.preprocess_input(array), processed


def predict_with_model(model, image: Image.Image) -> Prediction:
    model_input, processed = preprocess_image(image)
    probabilities = model.predict(model_input, verbose=0)[0]
    best_index = int(probabilities.argmax())
    return Prediction(
        label=CLASS_NAMES[best_index],
        confidence=float(probabilities[best_index]),
        probabilities={name: float(probabilities[index]) for index, name in enumerate(CLASS_NAMES)},
        processed_image=processed,
    )


class ImageClassifier:
    def __init__(self, model_path=MODEL_PATH) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Model not found at {model_path}. Run 'python train_model.py' first.")
        self.model = tf.keras.models.load_model(model_path)

    def predict(self, image: Image.Image) -> Prediction:
        return predict_with_model(self.model, image)


def save_samples() -> None:
    sample_dir = BASE_DIR / "samples"
    sample_dir.mkdir(exist_ok=True)
    metadata = {}
    for class_name in CLASS_NAMES:
        source = sorted((DATASET_DIR / "test" / class_name).glob("*.jpg"))[0]
        filename = f"{class_name}.jpg"
        shutil.copyfile(source, sample_dir / filename)
        metadata[filename] = class_name
    (sample_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train_model(epochs: int = 3, steps_per_epoch: int = 80) -> dict:
    if epochs < 1 or steps_per_epoch < 1:
        raise ValueError("Epochs and steps per epoch must be positive.")
    train_data, test_data = create_datasets()
    model = build_model()
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        train_data,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=test_data,
        verbose=2,
    )

    MODEL_PATH.parent.mkdir(exist_ok=True)
    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    test_loss, test_accuracy = model.evaluate(test_data, verbose=0)

    actual_labels = []
    predicted_labels = []
    for images, labels in test_data:
        probabilities = model.predict(images, verbose=0)
        predicted_labels.extend(probabilities.argmax(axis=1))
        actual_labels.extend(labels.numpy().argmax(axis=1))
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for actual, predicted in zip(actual_labels, predicted_labels):
        confusion[actual, predicted] += 1
    class_accuracy = {
        class_name: float(confusion[index, index] / max(1, confusion[index].sum()))
        for index, class_name in enumerate(CLASS_NAMES)
    }
    metrics = {
        "dataset": "IdenProf",
        "class_names": list(CLASS_NAMES),
        "training_rows": 9000,
        "test_rows": 2000,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "confusion_matrix": confusion.tolist(),
        "class_accuracy": class_accuracy,
        "history": {name: [float(value) for value in values] for name, values in history.history.items()},
    }
    (output_dir / "evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="Training")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set(title="Model accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="Training")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set(title="Model loss", xlabel="Epoch", ylabel="Loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_history.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(confusion, cmap="Blues")
    axis.set(
        title="IdenProf confusion matrix",
        xlabel="Predicted profession",
        ylabel="Actual profession",
        xticks=range(len(CLASS_NAMES)),
        yticks=range(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    axis.tick_params(axis="x", rotation=90)
    for actual in range(len(CLASS_NAMES)):
        for predicted in range(len(CLASS_NAMES)):
            axis.text(predicted, actual, str(confusion[actual, predicted]), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    test_files = [
        sorted((DATASET_DIR / "test" / class_name).glob("*.jpg"))[0]
        for class_name in CLASS_NAMES
    ]
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for index, (axis, image_path) in enumerate(zip(axes.flat, test_files)):
        with Image.open(image_path) as source:
            prediction = predict_with_model(model, source)
        axis.imshow(source)
        actual = CLASS_NAMES[index]
        axis.set_title(f"Predicted: {prediction.label}\nActual: {actual}", fontsize=9, color="green" if prediction.label == actual else "red")
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "sample_predictions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    save_samples()
    print(f"Test accuracy: {test_accuracy:.2%}")
    print(f"Model saved to {MODEL_PATH}")
    return metrics
