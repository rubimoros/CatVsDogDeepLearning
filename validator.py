import io
from typing import Tuple
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


def validate_image_file(file_bytes: bytes, filename: str) -> Tuple[bool, str, Image.Image | None]:
    """
    Args:
        file_bytes: Contenido binario del archivo subido.
        filename: Nombre original del archivo.

    Returns:
        Tupla (es_valida, mensaje, imagen_pil_rgb_o_None).
    """
    if not file_bytes:
        return False, "File is empty ,upload a valid file.", None

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        return (
            False,
            f"Image is too big ({size_mb:.1f} MB > {MAX_FILE_SIZE_MB} MB).",
            None,
        )

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        return (
            False,
            f"Format '.{ext}' not supported. Use JPG, JPEG o PNG.",
            None,
        )

    # 3. Validar integridad real y formato interno con Pillow (FR-3 / FR-8)
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
        img = Image.open(io.BytesIO(file_bytes))
        if img.format not in ALLOWED_PIL_FORMATS:
            return (
                False,
                f"({img.format}) is not JPG/JPEG/PNG.",
                None,
            )

        img_rgb = img.convert("RGB")
        return True, "valid Image.", img_rgb

    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        return (
            False,
            f"Image is corrupted ({exc}).",
            None,
        )
    except Exception as exc:
        return (
            False,
            f"Error: {exc}",
            None,
        )
