import base64
import csv
import io
import os
import time
from datetime import datetime, timezone

import torch
from flask import Flask, jsonify, render_template_string, request
from torchvision import transforms
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

from validator import MAX_FILE_SIZE_MB, validate_image_file

MODEL_NAME = os.getenv("MODEL_NAME", "microsoft/resnet-50")
MODEL_PATH = os.getenv("MODEL_PATH", "")
LOG_FILE = os.getenv("LOG_FILE", "outputs/predictions_log.csv")
PORT = int(os.getenv("PORT", "8080"))

app = Flask(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROCESSOR = None
MODEL = None
TRANSFORM = None
MODEL_STATUS = "Cargando..."


def find_latest_checkpoint(outputs_dir: str = "outputs") -> str | None:
    if not os.path.isdir(outputs_dir):
        return None
    pts = [
        os.path.join(outputs_dir, f)
        for f in os.listdir(outputs_dir)
        if f.endswith(".pt")
    ]
    if not pts:
        return None
    return max(pts, key=os.path.getmtime)


def load_model_and_processor():
    global PROCESSOR, MODEL, TRANSFORM, MODEL_STATUS

    ckpt_path = MODEL_PATH if MODEL_PATH and os.path.exists(MODEL_PATH) else find_latest_checkpoint()
    if ckpt_path is None:
        MODEL_STATUS = "No checkpoints"
        print(f"[AVISO] No .pt in 'outputs/'. Define MODEL_PATH.")

    PROCESSOR = AutoImageProcessor.from_pretrained(MODEL_NAME)
    size_info = PROCESSOR.size
    size = size_info.get("shortest_edge", size_info.get("height", 224))
    TRANSFORM = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=PROCESSOR.image_mean, std=PROCESSOR.image_std),
    ])

    if ckpt_path:
        checkpoint = torch.load(ckpt_path, map_location=DEVICE)
        if "model_config" in checkpoint:
          config_data = dict(checkpoint["model_config"])
          model_type = config_data.pop("model_type")
          config = AutoConfig.for_model(model_type, **config_data)
        else:
            config = AutoConfig.from_pretrained(
                MODEL_NAME,
                num_labels=2,
                id2label={0: "Cat", 1: "Dog"},
                label2id={"Cat": 0, "Dog": 1},
            )
        MODEL = AutoModelForImageClassification.from_config(config)
        MODEL.load_state_dict(checkpoint["model_state_dict"])
        MODEL_STATUS = f"Model ready · ResNet50 ({os.path.basename(ckpt_path)})"
    else:
        MODEL = AutoModelForImageClassification.from_pretrained(
            MODEL_NAME,
            num_labels=2,
            id2label={0: "Cat", 1: "Dog"},
            label2id={"Cat": 0, "Dog": 1},
            ignore_mismatched_sizes=True,
        )

    MODEL.to(DEVICE)
    MODEL.eval()
    print(f"[OK] {MODEL_STATUS} en dispositivo: {DEVICE}")


def log_prediction(predicted_class: str, confidence: float, duration_sec: float):
    os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)
    exists = os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 0
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["timestamp_utc", "predicted_class", "confidence_pct", "duration_sec"],
        )
        if not exists:
            writer.writeheader()
        writer.writerow({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "predicted_class": predicted_class,
            "confidence_pct": round(confidence * 100.0, 2),
            "duration_sec": round(duration_sec, 4),
        })


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Cat vs Dog Classifier</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { background: #f1f5f9; color: #0f172a; min-height: 100vh; display: flex; flex-direction: column; }
    header { background: #0f172a; color: #fff; padding: 14px 28px; display: flex; justify-content: space-between; align-items: center; }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.05rem; }
    .brand-icon { background: #2563eb; color: #fff; padding: 6px 9px; border-radius: 8px; }
    .badges { display: flex; gap: 10px; align-items: center; font-size: 0.85rem; }
    .badge { background: rgba(255,255,255,0.12); padding: 5px 12px; border-radius: 999px; }
    .badge-dot { display: inline-block; width: 8px; height: 8px; background: #22c55e; border-radius: 50%; margin-right: 6px; }
    main { max-width: 680px; width: 92%; margin: 40px auto; flex: 1; }
    h1 { font-size: 2rem; margin-bottom: 6px; }
    .subtitle { color: #475569; margin-bottom: 24px; }
    .card { background: #fff; border-radius: 14px; padding: 28px; box-shadow: 0 8px 24px rgba(15,23,42,0.06); }
    .card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; font-weight: 600; }
    .card-header span { color: #64748b; font-size: 0.85rem; font-weight: 500; }
    .drop-zone { border: 2px dashed #93c5fd; background: #f8fafc; border-radius: 12px; padding: 36px 20px; text-align: center; cursor: pointer; transition: 0.2s; }
    .drop-zone:hover, .drop-zone.dragover { background: #eff6ff; border-color: #2563eb; }
    .drop-zone img { max-height: 220px; max-width: 100%; border-radius: 8px; margin-top: 10px; display: none; margin-left: auto; margin-right: auto; }
    .btn { width: 100%; margin-top: 18px; padding: 14px; background: #1d4ed8; color: #fff; border: none; border-radius: 10px; font-size: 1rem; font-weight: 600; cursor: pointer; transition: 0.2s; }
    .btn:hover { background: #1e40af; }
    .btn:disabled { background: #94a3b8; cursor: not-allowed; }
    .result-bar { margin-top: 18px; background: #0f172a; color: #fff; padding: 14px 18px; border-radius: 10px; display: flex; justify-content: space-between; align-items: center; font-weight: 500; }
    .error-box { margin-top: 14px; padding: 12px 16px; border-radius: 8px; background: #fee2e2; color: #991b1b; display: none; font-size: 0.92rem; }
    .disclaimer { margin-top: 14px; font-size: 0.82rem; color: #64748b; text-align: center; }
    footer { text-align: center; padding: 18px; font-size: 0.85rem; color: #64748b; }
    footer a { color: #1d4ed8; text-decoration: none; font-weight: 600; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-icon">&#128062;</div>
      <span>Cat vs Dog Classifier</span>
    </div>
    <div class="badges">
      <div class="badge"><span class="badge-dot"></span>{{ model_status }}</div>
      <div class="badge">Group 13</div>
    </div>
  </header>

  <main>
    <h1>Classify a photo</h1>
    <p class="subtitle">Upload one photo of a cat or a dog. The model tells you which one it is and how sure it is.</p>

    <div class="card">
      <div class="card-header">
        <div>Upload image</div>
        <span>JPG or PNG (max {{ max_mb }} MB)</span>
      </div>

      <div class="drop-zone" id="dropZone">
        <div id="dropText">
          <div style="font-size:1.8rem; margin-bottom:6px;">&#8593;</div>
          <strong>Drag a photo here</strong> or click to browse
        </div>
        <img id="preview" alt="Preview" />
        <input type="file" id="fileInput" accept=".jpg,.jpeg,.png" style="display:none;" />
      </div>

      <button class="btn" id="classifyBtn" disabled>&#8594; Classify</button>

      <div class="error-box" id="errorBox"></div>

      <div class="result-bar">
        <span>Result</span>
        <span id="resultText">No image classified yet</span>
      </div>

      <p class="disclaimer">
        Only cats and dogs are in scope. Any other photo gives a meaningless label.
      </p>
    </div>
  </main>

  <footer>
    Running locally in Docker at <a href="http://localhost:8080">localhost:8080</a>
  </footer>

  <script>
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const preview = document.getElementById("preview");
    const dropText = document.getElementById("dropText");
    const classifyBtn = document.getElementById("classifyBtn");
    const resultText = document.getElementById("resultText");
    const errorBox = document.getElementById("errorBox");
    let selectedFile = null;

    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files.length) handleFile(fileInput.files[0]);
    });

    function handleFile(file) {
      selectedFile = file;
      errorBox.style.display = "none";
      const reader = new FileReader();
      reader.onload = (e) => {
        preview.src = e.target.result;
        preview.style.display = "block";
        dropText.style.display = "none";
      };
      reader.readAsDataURL(file);
      classifyBtn.disabled = false;
      resultText.textContent = "Ready to classify";
    }

    classifyBtn.addEventListener("click", async () => {
      if (!selectedFile) return;
      classifyBtn.disabled = true;
      classifyBtn.textContent = "Classifying...";
      errorBox.style.display = "none";

      const formData = new FormData();
      formData.append("image", selectedFile);

      try {
        const resp = await fetch("/predict", { method: "POST", body: formData });
        const data = await resp.json();
        if (!resp.ok) {
          errorBox.textContent = data.error || "Error processing image.";
          errorBox.style.display = "block";
          resultText.textContent = "Invalid image";
        } else {
          resultText.textContent = `${data.prediction} (${data.confidence.toFixed(1)}% · ${data.duration_ms} ms)`;
        }
      } catch (err) {
        errorBox.textContent = "Network or server error.";
        errorBox.style.display = "block";
      } finally {
        classifyBtn.disabled = false;
        classifyBtn.textContent = "→ Classify";
      }
    });
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    return render_template_string(
        HTML_TEMPLATE,
        model_status=MODEL_STATUS,
        max_mb=MAX_FILE_SIZE_MB,
    )


@app.route("/predict", methods=["POST"])
def predict():
    start_time = time.perf_counter()

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    file_bytes = file.read()

    is_valid, message, image_rgb = validate_image_file(file_bytes, file.filename)
    if not is_valid:
        return jsonify({"error": message}), 400

    try:
        tensor = TRANSFORM(image_rgb).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = MODEL(pixel_values=tensor).logits
            probs = torch.softmax(logits, dim=-1)[0]
            pred_idx = int(torch.argmax(probs).item())
            confidence = float(probs[pred_idx].item())

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        duration_sec = time.perf_counter() - start_time
        label = MODEL.config.id2label.get(pred_idx, "Dog" if pred_idx == 1 else "Cat")

        # Registro de la predicción (FR-9)
        log_prediction(label, confidence, duration_sec)

        return jsonify({
            "prediction": label,
            "confidence": round(confidence * 100.0, 2),
            "duration_ms": round(duration_sec * 1000.0, 1),
        })

    except Exception as exc:
        return jsonify({"error": f"Error during inference: {exc}"}), 500


if __name__ == "__main__":
    load_model_and_processor()
    app.run(host="0.0.0.0", port=PORT, debug=False)
