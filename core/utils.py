# core/utils.py
import numpy as np
import cv2
from PIL import Image

def pil_to_cv(pil_img: Image.Image) -> "np.ndarray":
    rgb = np.array(pil_img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def cv_to_pil(bgr: "np.ndarray") -> Image.Image:

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)
