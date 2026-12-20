# Ejecutar con Docker

## Requisitos

- Docker instalado y en ejecución.
- Al menos un checkpoint entrenado `.pt` dentro de `outputs/` antes de construir la imagen. El Dockerfile copia esos checkpoints y la aplicación carga el más reciente al arrancar.

## Construir la imagen

Desde la carpeta raíz del proyecto:

```bash
docker build -t catdog-ui .
```

La imagen instala las dependencias de `requirements.txt` y utiliza una imagen base de PyTorch.

## Iniciar la aplicación

```bash
docker run --rm -p 8080:8080 catdog-ui
```

Abre [http://localhost:8080](http://localhost:8080) en el navegador.

## Elegir un checkpoint

Si hay varios checkpoints en la imagen, puedes indicar cuál cargar con `MODEL_PATH`. La ruta es relativa a `/app` dentro del contenedor:

```bash
docker run --rm -p 8080:8080 \
  -e MODEL_PATH=outputs/resnet50_seed_123.pt \
  catdog-ui
```

Para incluir un checkpoint nuevo o actualizado, vuelve a construir la imagen después de colocarlo en `outputs/`:

```bash
docker build -t catdog-ui .
```
