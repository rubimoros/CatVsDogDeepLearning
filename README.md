# Run with Docker

## Requirements

- Docker installed and running.
- At least one trained `.pt` checkpoint in `outputs/` before building the image. The Dockerfile copies these checkpoints, and the app loads the most recently modified one at startup.

## Build the image

From the project root directory, run:

```bash
docker build -t catdog-ui .
```

The image installs the dependencies from `requirements.txt` and uses a PyTorch base image.

## Start the application

```bash
docker run --rm -p 8080:8080 catdog-ui
```

Open [http://localhost:8080](http://localhost:8080) in your browser.

## Choose a checkpoint

If the image contains multiple checkpoints, set `MODEL_PATH` to choose one. The path is relative to `/app` inside the container:

```bash
docker run --rm -p 8080:8080 \
  -e MODEL_PATH=outputs/resnet50_seed_123.pt \
  catdog-ui
```

To include a new or updated checkpoint, place it in `outputs/` and rebuild the image:

```bash
docker build -t catdog-ui .
```
