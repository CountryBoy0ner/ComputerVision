# core/ops_registry.py
from dataclasses import dataclass
from typing import Callable, Dict, List, Any
from .image_ops import (
    gray_avg, gray_hsv_value, binarize_otsu,
    normalize_minmax, equalize_hist, stretch_hist,
    gaussian_blur, sharpen_laplacian, sobel_edges,
    shift_cyclic, rotate,
    # 👇 добавь эти функции, иначе будет "not defined"
    hough_lines, hough_circles,
    local_stats, segment_region_texture
)

def _safe(params, name, default, cast):
    v = params.get(name, None)
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return default
    try:
        return cast(v)
    except Exception:
        return default


@dataclass
class FieldSpec:
    name: str
    type: str               # "bool" | "int" | "float" | "text"
    label: str
    default: Any = None
    min: float | None = None
    max: float | None = None
    step: float | None = None

@dataclass
class Operation:
    title: str
    func: Callable[[Any, Dict[str, Any]], Any]   # (pil_image, params) -> pil_image
    spec: List[FieldSpec]

# ---- Сам реестр ----
OP_REGISTRY: Dict[str, Operation] = {}

def register(op: Operation):
    OP_REGISTRY[op.title] = op

# ----- Обёртки-вызовы (приводим params к сигнатурам функций) -----

def _op_gray_avg(pil_img, params):
    return gray_avg(pil_img)

def _op_gray_hsv_value(pil_img, params):
    return gray_hsv_value(pil_img)

def _op_binarize_otsu(pil_img, params):
    invert = bool(params.get("invert", False))
    return binarize_otsu(pil_img, invert=invert)

def _op_normalize_minmax(pil_img, params):
    return normalize_minmax(pil_img)

def _op_equalize_hist(pil_img, params):
    return equalize_hist(pil_img)

def _op_stretch_hist(pil_img, params):
    clip = float(params.get("clip", 1.0))
    return stretch_hist(pil_img, clip_percent=clip)

def _op_gaussian(pil_img, params):
    k = int(params.get("ksize", 5))
    s = float(params.get("sigma", 0.0))
    return gaussian_blur(pil_img, ksize=k, sigma=s)

def _op_sharpen_lap(pil_img, params):
    a = float(params.get("alpha", 1.0))
    k = int(params.get("ksize", 3))
    return sharpen_laplacian(pil_img, alpha=a, ksize=k)

def _op_sobel(pil_img, params):
    k = int(params.get("ksize", 3))
    return sobel_edges(pil_img, ksize=k)

def _op_shift(pil_img, params):
    dx = int(params.get("dx", 0))
    dy = int(params.get("dy", 0))
    return shift_cyclic(pil_img, dx=dx, dy=dy)

def _op_rotate(pil_img, params):
    angle = float(params.get("angle", 0.0))
    cx = params.get("cx", None); cy = params.get("cy", None)
    cx = None if cx in ("", None) else float(cx)
    cy = None if cy in ("", None) else float(cy)
    scale = float(params.get("scale", 1.0))
    border_mode = params.get("border", "replicate")
    return rotate(pil_img, angle=angle, cx=cx, cy=cy, scale=scale, border_mode=border_mode)

def _op_hough_lines(pil_img, params):
    return hough_lines(
        pil_img,
        canny1=int(params.get("canny1", 50)),
        canny2=int(params.get("canny2", 150)),
        rho=float(params.get("rho", 1.0)),
        theta_deg=float(params.get("theta", 1.0)),
        threshold=int(params.get("threshold", 80)),
        min_len=int(params.get("min_len", 50)),
        max_gap=int(params.get("max_gap", 10)),
    )

def _op_hough_circles(pil_img, params):
    return hough_circles(
        pil_img,
        dp=float(params.get("dp", 1.2)),
        min_dist=float(params.get("min_dist", 30.0)),
        param1=float(params.get("param1", 150.0)),
        param2=float(params.get("param2", 40.0)),
        min_radius=int(params.get("min_radius", 0)),
        max_radius=int(params.get("max_radius", 0)),
    )

def _op_local_stats(pil_img, params):
    return local_stats(
        pil_img,
        ksize=int(params.get("ksize", 9)),
        metric=str(params.get("metric", "std")),
    )

def _op_segment_texture(pil_img, params):
    return segment_region_texture(
        pil_img,
        seed_x=int(params.get("seed_x", 0)),
        seed_y=int(params.get("seed_y", 0)),
        ksize=int(params.get("ksize", 9)),
        thr_mean=float(params.get("thr_mean", 10.0)),
        thr_std=float(params.get("thr_std", 10.0)),
        mask_only=bool(params.get("mask_only", False)),
        alpha=float(params.get("alpha", 0.35)),
    )

# ---- Регистрируем операции ----
register(Operation(
    title="Gray (average RGB)",
    func=_op_gray_avg,
    spec=[]
))
register(Operation(
    title="Gray (HSV Value)",
    func=_op_gray_hsv_value,
    spec=[]
))
register(Operation(
    title="Binarize (Otsu)",
    func=_op_binarize_otsu,
    spec=[FieldSpec(name="invert", type="bool", label="Invert (ч/б наоборот)", default=False)]
))
register(Operation(
    title="Normalize (min-max)",
    func=_op_normalize_minmax,
    spec=[]
))
register(Operation(
    title="Equalize histogram",
    func=_op_equalize_hist,
    spec=[]
))
register(Operation(
    title="Stretch histogram",
    func=_op_stretch_hist,
    spec=[FieldSpec(name="clip", type="float", label="Clip % (0..20)", default=1.0, min=0.0, max=20.0, step=0.5)]
))

register(Operation(
    title="Gaussian blur",
    func=_op_gaussian,
    spec=[
        FieldSpec(name="ksize", type="int",   label="Kernel (odd)", default=5, min=3, max=31, step=2),
        FieldSpec(name="sigma", type="float", label="Sigma",        default=0.0),
    ]
))
register(Operation(
    title="Sharpen (Laplacian)",
    func=_op_sharpen_lap,
    spec=[
        FieldSpec(name="alpha", type="float", label="Alpha", default=1.0),
        FieldSpec(name="ksize", type="int",   label="Kernel (odd)", default=3, min=1, max=7, step=2),
    ]
))
register(Operation(
    title="Sobel edges",
    func=_op_sobel,
    spec=[
        FieldSpec(name="ksize", type="int", label="Kernel (1,3,5,7)", default=3, min=1, max=7, step=2),
    ]
))
register(Operation(
    title="Shift (cyclic)",
    func=_op_shift,
    spec=[
        FieldSpec(name="dx", type="int", label="dx (cols)", default=50),
        FieldSpec(name="dy", type="int", label="dy (rows)", default=0),
    ]
))
register(Operation(
    title="Rotate",
    func=_op_rotate,
    spec=[
        FieldSpec(name="angle",  type="float", label="Angle (deg)", default=30.0),
        FieldSpec(name="cx",     type="float", label="Cx (opt)",    default=None),
        FieldSpec(name="cy",     type="float", label="Cy (opt)",    default=None),
        FieldSpec(name="scale",  type="float", label="Scale",       default=1.0),
        FieldSpec(name="border", type="text",  label="Border [replicate|constant|wrap]", default="replicate"),
    ]
))

register(Operation(
    title="Hough: Lines",
    func=_op_hough_lines,
    spec=[
        FieldSpec("canny1", "int", "Canny T1", 50, 0, 255, 5),
        FieldSpec("canny2", "int", "Canny T2", 150, 0, 255, 5),
        FieldSpec("rho", "float", "rho (px)", 1.0),
        FieldSpec("theta", "float", "theta (deg)", 1.0),
        FieldSpec("threshold", "int", "Votes", 80, 1, 500, 1),
        FieldSpec("min_len", "int", "minLineLength", 50, 0, 1000, 5),
        FieldSpec("max_gap", "int", "maxLineGap", 10, 0, 200, 1),
    ]
))

register(Operation(
    title="Hough: Circles",
    func=_op_hough_circles,
    spec=[
        FieldSpec("dp", "float", "dp", 1.2),
        FieldSpec("min_dist", "float", "minDist", 30.0),
        FieldSpec("param1", "float", "param1 (Canny)", 150.0),
        FieldSpec("param2", "float", "param2 (accum)", 40.0),
        FieldSpec("min_radius", "int", "minRadius", 0, 0, 999, 1),
        FieldSpec("max_radius", "int", "maxRadius", 0, 0, 999, 1),
    ]
))

register(Operation(
    title="Local stats (mean/std)",
    func=_op_local_stats,
    spec=[
        FieldSpec("ksize", "int", "Kernel (odd)", 9, 3, 51, 2),
        FieldSpec("metric", "text", "metric [mean|std|both]", "std"),
    ]
))

register(Operation(
    title="Segmentation (texture, seed)",
    func=_op_segment_texture,
    spec=[
        FieldSpec("seed_x", "int", "Seed X", 0),
        FieldSpec("seed_y", "int", "Seed Y", 0),
        FieldSpec("ksize", "int", "Kernel (odd)", 9, 3, 51, 2),
        FieldSpec("thr_mean", "float", "thr mean", 10.0),
        FieldSpec("thr_std", "float", "thr std", 10.0),
        FieldSpec("mask_only", "bool", "Mask only", False),
        FieldSpec("alpha", "float", "Overlay α (0..1)", 0.35),
    ]
))


# ---- Утилиты для UI ----
def get_titles() -> List[str]:
    return list(OP_REGISTRY.keys())

def get_spec(title: str) -> List[FieldSpec]:
    op = OP_REGISTRY.get(title)
    return op.spec if op else []

def call_operation(title: str, pil_img, params: Dict[str, Any]):
    op = OP_REGISTRY.get(title)
    if not op:
        raise ValueError(f"Unknown operation: {title}")
    return op.func(pil_img, params)
