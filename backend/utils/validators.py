from pathlib import Path
from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


def validate_image(file: FileStorage, config):
    if file is None or not file.filename:
        raise ValueError("No image file was uploaded")
    filename = secure_filename(file.filename)
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in config["ALLOWED_EXTENSIONS"]:
        raise ValueError("Unsupported file format. Use JPG, JPEG, or PNG")
    if file.mimetype and file.mimetype not in config["ALLOWED_MIME_TYPES"]:
        raise ValueError("Invalid image MIME type")
    try:
        file.stream.seek(0)
        with Image.open(file.stream) as image:
            image.verify()
        file.stream.seek(0)
        with Image.open(file.stream) as image:
            if image.width < 1 or image.height < 1:
                raise ValueError("Image has invalid dimensions")
        file.stream.seek(0)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded file is not a valid image") from exc
    return extension
