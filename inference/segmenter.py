import torch
import os
import yaml
import cv2
import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path
from dotenv import load_dotenv
from typing import Union, Optional, Tuple
from utils.logger_setup import get_logger
from utils.transforms import get_transform_with_resize
from models.DeepLabV3Plus import create_model


load_dotenv()
_logger = get_logger('inference')
_config_path = os.getenv('CONFIG_PATH')
with open(_config_path) as f:
    _config = yaml.safe_load(f)['inference']

_MODEL_STRIDE = _config.get('model_stride', 32)
_INFERENCE_MAX_SIZE = _config.get('image_max_size', 1024)
_TTA_ENABLED = _config.get('tta', True)
_TTA_MODE = _config.get('tta_mode', 'flip')
_ADD_NOISE = _config.get('add_noise', False)
_NOISE_STD = _config.get('noise_std', 0.005)
_MORPH_KERNEL = _config.get('morphology_kernel_size', 3)
_BLUR_KERNEL = _config.get('blur_kernel_size', 5)
_RESIZE_INTERPOLATION = _config.get('resize_interpolation', 'LANCZOS')

_PIL_INTERPOLATIONS = {
    'NEAREST': Image.NEAREST,
    'BILINEAR': Image.BILINEAR,
    'BICUBIC': Image.BICUBIC,
    'LANCZOS': Image.LANCZOS,
}


@st.cache_resource
def get_model():
    model_path = os.getenv('MODEL_PATH', 'models/BinarySegmentation_model.pt')
    return load_model(model_path)


def load_model(model_path: Union[str, Path]):
    _logger.info(f"Loading model from {model_path}")
    use_cuda = _config.get('use_cuda', False) and torch.cuda.is_available()
    device = 'cuda' if use_cuda else 'cpu'
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    _model = create_model(config=checkpoint['config'])
    _model.to(device)
    _model.load_state_dict(checkpoint['model_state_dict'])

    _logger.debug("Model loaded to %s", device)
    _model.eval()
    return _model, device


def pred_with_tta(model, image_tensor: torch.Tensor, mode: Optional[str] = 'flip'):
    model.eval()
    with torch.no_grad():
        pred = torch.sigmoid(model(image_tensor))

        if mode == 'flip':
            flipped = torch.flip(image_tensor, dims=[3])
            pred_flip = torch.sigmoid(model(flipped))
            pred_flip_back = torch.flip(pred_flip, dims=[3])
            pred_avg = (pred + pred_flip_back) / 2.0

        elif mode == 'flip_rot90':
            preds = [pred]

            flipped_h = torch.flip(image_tensor, dims=[3])
            pred_flip_h = torch.sigmoid(model(flipped_h))
            pred_flip_h_back = torch.flip(pred_flip_h, dims=[3])
            preds.append(pred_flip_h_back)

            flipped_v = torch.flip(image_tensor, dims=[2])
            pred_flip_v = torch.sigmoid(model(flipped_v))
            pred_flip_v_back = torch.flip(pred_flip_v, dims=[2])
            preds.append(pred_flip_v_back)

            rot90 = torch.rot90(image_tensor, k=1, dims=[2, 3])
            pred_rot90 = torch.sigmoid(model(rot90))
            pred_rot90_back = torch.rot90(pred_rot90, k=-1, dims=[2, 3])
            preds.append(pred_rot90_back)

            rot270 = torch.rot90(image_tensor, k=-1, dims=[2,3])
            pred_rot270 = torch.sigmoid(model(rot270))
            pred_rot270_back = torch.rot90(pred_rot270, k=1, dims=[2, 3])
            preds.append(pred_rot270_back)

            pred_avg = torch.stack(preds).mean(dim=0)

        else:
            _logger.warning("TTA uncorrected mod: %s. TTA skipped", mode)
            pred_avg = pred

    return pred_avg


def postprocess_mask(
    pred: np.ndarray,
    original_size: Tuple[int, int],
    threshold: float = 0.5,
    morph_kernel: int = 3,
    blur_kernel: int = 5,
    interpolation: str = 'LANCZOS'
) -> np.ndarray:

    binary = (pred > threshold).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    if blur_kernel > 0:
        binary = cv2.GaussianBlur(binary.astype(np.float32), (blur_kernel, blur_kernel), 0)

    pil_mask = Image.fromarray((binary * 255).astype(np.uint8))
    pil_mask = pil_mask.resize(original_size, _PIL_INTERPOLATIONS[interpolation])

    final_mask = (np.array(pil_mask) > 127).astype(np.uint8) * 255
    return final_mask


def remove_background(image_path: Union[str, Path], threshold: float = 0.5):
    _model, device = get_model()

    _logger.info(f"Processing {image_path} with threshold={threshold}")
    image = Image.open(image_path).convert('RGB')

    orig_w, orig_h = image.size
    image_size = (orig_w, orig_h)
    scale = _INFERENCE_MAX_SIZE / max(image_size)
    if scale >= 1.0:
        new_w, new_h = orig_w, orig_h
    else:
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

    new_w = max((new_w // _MODEL_STRIDE) * _MODEL_STRIDE, _MODEL_STRIDE)
    new_h = max((new_h // _MODEL_STRIDE) * _MODEL_STRIDE, _MODEL_STRIDE)

    transforms = get_transform_with_resize(new_w, new_h)
    image_tensor = transforms(image).unsqueeze(0).to(device)

    if _ADD_NOISE:
        noise = torch.rand_like(image_tensor) * _NOISE_STD
        image_tensor = image_tensor + noise
    if _TTA_ENABLED:
        pred = pred_with_tta(_model, image_tensor, mode=_TTA_MODE)
    else:
        with torch.no_grad():
            pred = torch.sigmoid(_model(image_tensor))

    mask_np = pred.squeeze().cpu().numpy()

    final_mask = postprocess_mask(
        mask_np,
        original_size=image_size,
        threshold=threshold,
        morph_kernel=_MORPH_KERNEL,
        blur_kernel=_BLUR_KERNEL,
        interpolation=_RESIZE_INTERPOLATION
    )

    result = Image.new("RGBA", image_size)
    result.paste(image, (0, 0))
    result.putalpha(Image.fromarray(final_mask))

    return result