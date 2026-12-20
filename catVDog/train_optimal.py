"""Entrena ResNet-50 desde cero y registra resultados, historial y checkpoint."""

import argparse
import csv
import json
import os
import secrets
import time

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from datasets import load_dataset
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

MODEL_NAME = "microsoft/resnet-50"
DATASET_NAME = "microsoft/cats_vs_dogs"
LEARNING_RATE = 1e-4
BATCH_SIZE = 32
EPOCHS = 3
WEIGHT_DECAY = 0.01
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
OUTPUT_DIR = "outputs"


class CatDogDataset(Dataset):
    """Convierte ejemplos del dataset de Hugging Face en tensores para PyTorch."""

    def __init__(self, dataset, transform):
        # dataset contiene las imágenes y etiquetas de un split (train, val o test).
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # Hugging Face entrega una imagen y su clase; el modelo espera RGB y un tensor.
        item = self.dataset[index]
        image = item["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        return self.transform(image), torch.tensor(int(item["labels"]), dtype=torch.long)

def make_data_loaders(processor, seed):
    """Descarga el dataset, crea splits estratificados y prepara los DataLoaders."""
    raw_dataset = load_dataset(DATASET_NAME, split="train")
    # Separa train del bloque restante conservando la proporción de cada clase.
    train_and_holdout = raw_dataset.train_test_split(
        test_size=1.0 - TRAIN_RATIO,
        stratify_by_column="labels",
        seed=seed,
    )
    # Divide el bloque restante en validación y test según sus proporciones relativas.
    holdout = train_and_holdout["test"].train_test_split(
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        stratify_by_column="labels",
        seed=seed,
    )
    train_data = train_and_holdout["train"]
    val_data = holdout["train"]
    test_data = holdout["test"]

    # Usa el tamaño, media y desviación del processor para el preprocesamiento ResNet.
    size_info = processor.size
    size = size_info.get("shortest_edge", size_info.get("height", 224))
    normalize = transforms.Normalize(
        mean=processor.image_mean,
        std=processor.image_std,
    )
    # En train se aplican aumentos aleatorios; val y test usan una transformación fija.
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        normalize,
    ])

    # pin_memory puede acelerar el envío de lotes a una GPU CUDA.
    common = {"pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(
        CatDogDataset(train_data, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
        **common,
    )
    val_loader = DataLoader(
        CatDogDataset(val_data, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        **common,
    )
    test_loader = DataLoader(
        CatDogDataset(test_data, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        **common,
    )
    split_sizes = {
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "test_samples": len(test_data),
    }
    return train_loader, val_loader, test_loader, split_sizes


def evaluate(model, loader, criterion, device):
    """Calcula pérdida y métricas sin actualizar los pesos del modelo."""
    model.eval()
    total_loss = 0.0
    predictions, labels_seen, inference_times = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            start = time.perf_counter()
            logits = model(pixel_values=images).logits
            # La GPU ejecuta operaciones de forma asíncrona; sincroniza para medir bien el tiempo.
            if device.type == "cuda":
                torch.cuda.synchronize()
            inference_times.append((time.perf_counter() - start) / len(images))
            total_loss += criterion(logits, labels).item() * len(images)
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
            labels_seen.extend(labels.cpu().tolist())

    # En Cats vs Dogs hay dos clases; average='binary' calcula métricas para la clase positiva.
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels_seen, predictions, average="binary", zero_division=0
    )
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(labels_seen, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": confusion_matrix(labels_seen, predictions).tolist(),
        "inference_time_sec_per_image": float(np.mean(inference_times)),
    }


def append_csv(path, row):
    """Añade una fila a un CSV y escribe la cabecera si el archivo aún no existe."""
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run(seed=None):
    # Sin seed explícita, usa una nueva en cada ejecución; se guarda luego en resultados.
    if seed is None:
        seed = secrets.randbelow(2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Seed: {seed} | Dispositivo: {device}")
    print("Inicialización: pesos aleatorios, sin checkpoint preentrenado.")

    # El processor define cómo normalizar imágenes. AutoConfig obtiene la arquitectura.
    # Ninguno carga pesos entrenados: from_config inicializa todos los pesos aleatoriamente.
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "Cat", 1: "Dog"},
        label2id={"Cat": 0, "Dog": 1},
        ignore_mismatched_sizes=True
    )

    model.to(device)
    # Prepara los conjuntos y el optimizador para ajustar todos los parámetros del modelo.
    train_loader, val_loader, test_loader, split_sizes = make_data_loaders(processor, seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    history = []
    best_val_accuracy = -1.0
    best_weights = None
    train_start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum, predictions, labels_seen = 0.0, [], []
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            # Paso de entrenamiento: predicción, pérdida, gradientes y actualización de pesos.
            optimizer.zero_grad()
            logits = model(pixel_values=images).logits
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(images)
            predictions.extend(logits.argmax(dim=-1).detach().cpu().tolist())
            labels_seen.extend(labels.detach().cpu().tolist())

        # Calcula métricas de train y valida al final de cada época.
        train_loss = loss_sum / len(train_loader.dataset)
        train_accuracy = accuracy_score(labels_seen, predictions)
        val_metrics = evaluate(model, val_loader, criterion, device)
        history_row = {
            "seed": seed,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "epoch_duration_sec": time.perf_counter() - epoch_start,
        }
        history.append(history_row)
        # Conserva una copia de los pesos de la época con mejor accuracy de validación.
        if val_metrics["accuracy"] >= best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_weights = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        print(
            f"Época {epoch}/{EPOCHS} | train loss={train_loss:.4f} | "
            f"train acc={train_accuracy:.4f} | val acc={val_metrics['accuracy']:.4f}"
        )

    # El test se evalúa una sola vez con el mejor modelo seleccionado por validación.
    train_time = time.perf_counter() - train_start
    model.load_state_dict(best_weights)
    test_metrics = evaluate(model, test_loader, criterion, device)
    # Guarda pesos, arquitectura y parámetros necesarios para reconstruir el modelo.
    checkpoint_path = os.path.join(OUTPUT_DIR, f"resnet50_seed_{seed}.pt")
    torch.save({
        "model_state_dict": best_weights,
        "model_config": model.config.to_dict(),
        "seed": seed,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "best_validation_accuracy": best_val_accuracy,
    }, checkpoint_path)

    # Una fila resume configuración, métricas finales, hardware y tamaños de los splits.
    result = {
        "seed": seed,
        "initialization": "random",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "best_validation_accuracy": best_val_accuracy,
        "test_accuracy": test_metrics["accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "test_loss": test_metrics["loss"],
        "test_confusion_matrix": json.dumps(test_metrics["confusion_matrix"]),
        "inference_time_sec_per_image": test_metrics["inference_time_sec_per_image"],
        "train_time_sec": train_time,
        "checkpoint": checkpoint_path,
        **split_sizes,
    }
    # Guarda resumen e historial por separado para facilitar su análisis posterior.
    append_csv(os.path.join(OUTPUT_DIR, "results.csv"), result)
    for row in history:
        append_csv(os.path.join(OUTPUT_DIR, "training_history.csv"), row)
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Resultados y checkpoint guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    # --seed es opcional: omitirlo genera una ejecución nueva; indicarlo permite reproducirla.
    parser = argparse.ArgumentParser(description="Entrenar ResNet-50 desde cero")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Seed opcional; si se omite se genera una nueva para esta ejecución",
    )
    args = parser.parse_args()
    run(seed=args.seed)
