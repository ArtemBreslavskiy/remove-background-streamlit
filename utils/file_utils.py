import os
import uuid
from pathlib import Path
from typing import Union


ALLOWED_EXTENSIONS = {'.png', '.jpg', '.jpeg'}


def is_allowed_file(filename: str):
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS


def generate_unique_filename(original_name: str):
    ext = Path(original_name).suffix.lower()
    return f"{uuid.uuid4().hex}.png"


def save_uploaded_file(uploaded_file, destination_dir: Union[str, Path]) -> str:
    os.makedirs(destination_dir, exist_ok=True)
    unique_name = generate_unique_filename(uploaded_file.name)
    save_path = Path(destination_dir) / unique_name
    with open(save_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    return str(save_path)