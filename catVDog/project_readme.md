# Cat vs Dog Image Classification System

A complete deep learning project that trains a **ResNet-50** Convolutional Neural Network (CNN) for binary classification (*Cat* vs *Dog*) and deploys it as an interactive web application inside a Docker container.

**Optimized Hyperparameters (from Milestone 2 DoE):**
- `learning_rate = 1e-4`
- `batch_size = 32`
- `epochs = 3`
- Dataset split: `70%` Training / `15%` Validation / `15%` Test (`microsoft/cats_vs_dogs`)

---

## Project Structure

```text
.
├── train_optimal.py    # Training, validation, test evaluation & checkpoint saving
├── catVDog.py          # Flask web UI, model inference & prediction logging
├── validator.py        # Image validation module (format, size & integrity checks)
├── requirements.txt    # Python dependencies (ready for local & Docker setups)
├── Dockerfile          # Container definition (uses PyTorch CUDA runtime)
└── outputs/            # Generated checkpoints (.pt), metrics CSVs & UI logs
```

---

## 1. Environment Setup

Create and activate a virtual environment from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Installing PyTorch with CUDA (Local Training)
The project uses PyTorch and automatically selects CUDA when available; otherwise, it falls back to CPU. To train on an NVIDIA GPU, install the matching CUDA variant first using the [official PyTorch selector](https://pytorch.org/get-started/locally/).

Verify that PyTorch detects your GPU:
```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA not available')"
```

### Installing Dependencies (`requirements.txt`)
After installing PyTorch (or directly when inside the Docker image, which already includes PyTorch), install the remaining dependencies using:

```powershell
python -m pip install -r requirements.txt
```

> **Note:** `torch` and `torchvision` are intentionally omitted from `requirements.txt` so that running it does not overwrite your CUDA-enabled PyTorch installation.

---

## 2. Training the Model

Run the training script:

```powershell
python train_optimal.py
```

If you omit `--seed`, a new random seed is generated and recorded in `outputs/results.csv`. To reproduce a specific run, fix the seed:

```powershell
python train_optimal.py --seed 101
```

**Outputs generated in `outputs/`:**
- `results.csv` — Final test metrics, hardware info, split sizes, and hyperparameters.
- `training_history.csv` — Loss, accuracy, and duration per epoch.
- `resnet50_seed_<seed>.pt` — Best model weights (selected by validation accuracy) and model configuration.

> The first run requires an internet connection to download the dataset and processor metadata from Hugging Face.

---

## 3. Running the Web Interface (UI)

Launch the Flask web application locally:

```powershell
python catVDog.py
```

Open your browser and go to **`http://localhost:8080`**.

By default, `catVDog.py` automatically loads the most recent `.pt` checkpoint inside `outputs/`. You can override the model path or port using environment variables:

```powershell
$env:MODEL_PATH="outputs/resnet50_seed_101.pt"
$env:PORT="8080"
python catVDog.py
```

### How the Interface & Validation Work

The UI follows a 4-stage pipeline aligned with the project's SRS and Model Card:

1. **Input (`FR-1`):** Users drag and drop a single image or click to browse for a file in the web UI.
2. **Validation (`validator.py` — `FR-2`, `FR-3`, `FR-8`):** Before reaching the model, every uploaded file is checked for:
   - Non-empty payload and maximum file size (**10 MB**).
   - Allowed file extensions (`.jpg`, `.jpeg`, `.png`).
   - Real file integrity using Pillow (`Image.verify()`) to catch corrupted, truncated, or disguised files.
   - Safe conversion to **RGB** (3 channels).
3. **Preprocessing & Inference (`catVDog.py` — `FR-4`, `FR-5`, `FR-6`):** The validated image is resized, normalized using the ResNet-50 `AutoImageProcessor` parameters, converted to a tensor, and passed through the model.
4. **Output & Logging (`FR-7`, `FR-9`, `NFR-3`):** The UI displays the predicted label (**Cat** or **Dog**), confidence score (`%`), and inference duration (ms). Every prediction is logged to `outputs/predictions_log.csv` with a UTC timestamp.

> **Scope Warning:** The model is strictly trained for binary classification of a **single clearly visible cat or dog**. Uploading out-of-scope images (people, objects, wildlife, multiple animals, etc.) will still produce a Cat/Dog label, but the result will be meaningless.

---

## 4. Docker Deployment

Build and run the containerized application (base image: `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`):

```bash
docker build -t catdog-ui .
docker run -p 8080:8080 catdog-ui
```

Once running, open **`http://localhost:8080`** in your browser.