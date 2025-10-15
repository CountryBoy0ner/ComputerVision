# core/image_ops.py
import cv2
import numpy as np
from PIL import Image
from .utils import pil_to_cv, cv_to_pil


def gray_avg(pil_img: Image.Image) -> Image.Image:
    """
    Градации серого как среднее по каналам: I = (R+G+B)/3.
    Возвращаем 3-канальное RGB (удобно для одинакового показа в UI).
    """
    rgb = np.array(pil_img, dtype=np.uint8)              # RGB [H,W,3]
    gray = (rgb.mean(axis=2)).astype(np.uint8)           # [H,W]
    gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)    # [H,W,3]
    return Image.fromarray(gray_rgb)

def gray_hsv_value(pil_img: Image.Image) -> Image.Image:
    """
    Градации серого через HSV: берём канал Value .
    """
    rgb = np.array(pil_img, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)           # [H,W,3]
    v = hsv[:, :, 2]                                     # [H,W]
    v_rgb = cv2.cvtColor(v, cv2.COLOR_GRAY2RGB)          # [H,W,3]
    return Image.fromarray(v_rgb)


def binarize_otsu(pil_img: Image.Image, invert: bool = False) -> Image.Image:
    """
    Бинаризация по Оцу.
    1) переводим в серое (RGB -> GRAY),
    2) cv2.threshold(..., THRESH_BINARY + THRESH_OTSU) автоматически подбирает порог,
    3) при invert=True используем THRESH_BINARY_INV.
    Возвращаем 3-канальный RGB (удобно для UI).
    """
    rgb = np.array(pil_img, dtype=np.uint8)                 # (H,W,3) RGB
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)            # (H,W) GRAY

    flag = cv2.THRESH_BINARY + cv2.THRESH_OTSU
    if invert:
        flag = cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    temp, th = cv2.threshold(gray, 0, 255, flag)               # (H,W) 0/255
    th_rgb = cv2.cvtColor(th, cv2.COLOR_GRAY2RGB)           # снова (H,W,3) RGB для UI
    return Image.fromarray(th_rgb)

def normalize_minmax(pil_img: Image.Image) -> Image.Image:
    """
    Линейно растянуть яркости в диапазон [0..255] по min/max.
    Чувствительно к выбросам.
    """
    rgb = np.array(pil_img, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)              # (H,W)
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX) # (H,W), uint8
    norm_rgb = cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)         # (H,W,3)
    return Image.fromarray(norm_rgb)

def equalize_hist(pil_img: Image.Image) -> Image.Image:
    """
    Гистограммная эквализация — «разравнять» распределение яркости.
    Усиливает локальный контраст, может усилить шум.
    """
    rgb = np.array(pil_img, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    eq = cv2.equalizeHist(gray)                                # (H,W)
    eq_rgb = cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(eq_rgb)

def stretch_hist(pil_img: Image.Image, clip_percent: float = 1.0) -> Image.Image:
    """
    Растяжение гистограммы с обрезкой хвостов по перцентилям.
    clip_percent=1.0 означает обрезать 1% снизу и 1% сверху (устойчиво к выбросам).
    """
    rgb = np.array(pil_img, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    clip = float(clip_percent)
    clip = max(0.0, min(clip, 20.0))   # разумные пределы 0..20%

    low = np.percentile(gray, clip)
    high = np.percentile(gray, 100.0 - clip)
    if high - low < 1e-6:
        out = np.clip(gray, 0, 255).astype(np.uint8)
    else:
        out = (gray - low) * (255.0 / (high - low))
        out = np.clip(out, 0, 255).astype(np.uint8)

    out_rgb = cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(out_rgb)


def normalize_minmax_color(pil_img: Image.Image) -> Image.Image:
    """Min–max для яркости Y в YCrCb, цвета (Cr,Cb) сохраняем."""
    bgr = pil_to_cv(pil_img)                                 # PIL(RGB) -> BGR
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)           # BGR -> YCrCb
    y, cr, cb = cv2.split(ycrcb)
    y = cv2.normalize(y, None, 0, 255, cv2.NORM_MINMAX)      # растяжение Y
    out = cv2.merge([y, cr, cb])
    bgr_out = cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)         # обратно в BGR
    return cv_to_pil(bgr_out)                                # BGR -> PIL(RGB)

def equalize_hist_color(pil_img: Image.Image) -> Image.Image:
    """Гистограммная эквализация только канала Y в YCrCb."""
    bgr = pil_to_cv(pil_img)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    out = cv2.merge([y_eq, cr, cb])
    bgr_out = cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)
    return cv_to_pil(bgr_out)

def stretch_hist_color(pil_img: Image.Image, clip_percent: float = 1.0) -> Image.Image:
    """Растяжение по перцентилям только для Y; цвета сохраняем."""
    bgr = pil_to_cv(pil_img)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    clip = float(max(0.0, min(clip_percent, 20.0)))
    yf = y.astype(np.float32)
    low  = np.percentile(yf, clip)
    high = np.percentile(yf, 100.0 - clip)

    if high - low < 1e-6:
        y_out = np.clip(yf, 0, 255).astype(np.uint8)
    else:
        y_out = (yf - low) * (255.0 / (high - low))
        y_out = np.clip(y_out, 0, 255).astype(np.uint8)

    out = cv2.merge([y_out, cr, cb])
    bgr_out = cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)
    return cv_to_pil(bgr_out)

def gaussian_blur(pil_img: Image.Image, ksize: int = 5, sigma: float = 0.0) -> Image.Image:
    """
    Гауссово размытие. ksize — нечётный (3,5,7,...). sigma=0 => авто по ksize.
    Работает в цвете (BGR) — размытие по каждому каналу.
    """
    bgr = pil_to_cv(pil_img)
    k = int(max(3, ksize) // 2 * 2 + 1)  # делаем нечётным
    out = cv2.GaussianBlur(bgr, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))
    return cv_to_pil(out)

def sharpen_laplacian(pil_img: Image.Image, alpha: float = 0.7, ksize: int = 3) -> Image.Image:
    # 1) в BGR и яркость
    bgr  = pil_to_cv(pil_img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 2) нечётный размер ядра: 1,3,5,7,...
    k = int(max(1, ksize) // 2 * 2 + 1)

    # 3) знаковый лапласиан (БЕЗ abs и без -128!)
    lap = cv2.Laplacian(gray, ddepth=cv2.CV_32F, ksize=k)

    # 4) вычитаем его из исходного изображения (поканально)
    out_f = bgr.astype(np.float32) - alpha * lap[..., None]

    # 5) ограничиваем диапазон и приводим к uint8
    out = np.clip(out_f, 0, 255).astype(np.uint8)
    return cv_to_pil(out)


def sobel_edges(pil_img: Image.Image, ksize: int = 3) -> Image.Image:
    """
    Градиент Собеля -> модуль градиента. ksize: 1,3,5,7.
    Возвращаем 3-канальный RGB (R=G=B).
    """
    bgr = pil_to_cv(pil_img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = int(max(1, ksize) // 2 * 2 + 1)

    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=k)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=k)
    mag = cv2.magnitude(sx, sy)
    mag = np.clip(255 * mag / (mag.max() + 1e-8), 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(mag, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb)

# --- ГЕОМЕТРИЧЕСКИЕ ПРЕОБРАЗОВАНИЯ ---

def shift_cyclic(pil_img: Image.Image, dx: int = 0, dy: int = 0) -> Image.Image:
    """
    Циклический сдвиг на dx, dy пикселей: выпавшие пиксели заходят с другой стороны.
    """
    rgb = np.array(pil_img, dtype=np.uint8)  # RGB
    out = np.roll(rgb, shift=int(dy), axis=0)
    out = np.roll(out, shift=int(dx), axis=1)
    return Image.fromarray(out)

def rotate(pil_img: Image.Image, angle: float = 0.0, cx: float | None = None,
           cy: float | None = None, scale: float = 1.0, border_mode: str = "replicate") -> Image.Image:
    """
    Поворот вокруг произвольного центра (cx,cy). Если не задан — центр изображения.
    scale — масштаб. border_mode: 'replicate'|'constant'|'wrap'.
    """
    bgr = pil_to_cv(pil_img)
    h, w = bgr.shape[:2]
    if cx is None or cy is None:
        center = (w / 2.0, h / 2.0)
    else:
        center = (float(cx), float(cy))
    M = cv2.getRotationMatrix2D(center, float(angle), float(scale))

    bm = border_mode.lower()
    if bm == "wrap":
        border = cv2.BORDER_WRAP
    elif bm == "constant":
        border = cv2.BORDER_CONSTANT
    else:
        border = cv2.BORDER_REPLICATE

    out = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border)
    return cv_to_pil(out)


# -------------------------------------------------------------------- HOUGH ----------------------------------------------------------------------------------------------------
def hough_lines(pil_img: Image.Image,
                canny1: int = 50, canny2: int = 150,
                rho: float = 1.0, theta_deg: float = 1.0,
                threshold: int = 80, min_len: int = 50, max_gap: int = 10) -> Image.Image:
    """
    Поиск прямых (HoughLinesP) с обязательным Canny.
    Рисуем найденные линии поверх исходного изображения (красным).
    """
    bgr = pil_to_cv(pil_img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, int(canny1), int(canny2))
    lines = cv2.HoughLinesP(edges,
                            rho=float(rho),
                            theta=np.deg2rad(float(theta_deg)),
                            threshold=int(threshold),
                            minLineLength=int(min_len),
                            maxLineGap=int(max_gap))
    out = bgr.copy()
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0, :]:
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    return cv_to_pil(out)


# ---- HOUGH: ОКРУЖНОСТИ ----
def hough_circles(pil_img: Image.Image,
                  dp: float = 1.2, min_dist: float = 30.0,
                  param1: float = 150.0, param2: float = 40.0,
                  min_radius: int = 0, max_radius: int = 0) -> Image.Image:
    """
    Поиск окружностей (HoughCircles, градиентный метод).
    param1 — порог Canny, param2 — порог аккум. для центров.
    Рисуем окружности (зелёным) и центры (красным).
    """
    bgr = pil_to_cv(pil_img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT,
                               dp=float(dp), minDist=float(min_dist),
                               param1=float(param1), param2=float(param2),
                               minRadius=int(min_radius), maxRadius=int(max_radius))
    out = bgr.copy()
    if circles is not None:
        for x, y, r in np.uint16(np.around(circles[0])):
            cv2.circle(out, (int(x), int(y)), int(r), (0, 255, 0), 2)
            cv2.circle(out, (int(x), int(y)), 2, (0, 0, 255), 3)
    return cv_to_pil(out)


# ---- ЛОКАЛЬНЫЕ СТАТ. ПРИЗНАКИ ----
def local_stats(pil_img: Image.Image, ksize: int = 9, metric: str = "std") -> Image.Image:
    """
    Локальные среднее/стандартное отклонение по окну ksize×ksize.
    metric: 'mean' | 'std' | 'both'
    - 'mean' / 'std' -> серое изображение
    - 'both' -> псевдоцвет: R=std, G=mean, B=0
    """
    rgb = np.array(pil_img, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = int(max(3, ksize) // 2 * 2 + 1)

    mean = cv2.blur(gray, (k, k))
    sqmean = cv2.blur(gray * gray, (k, k))
    var = np.maximum(sqmean - mean * mean, 0.0)
    std = np.sqrt(var)

    def norm01(x):
        return cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    metric = (metric or "std").lower()
    if metric == "mean":
        out = cv2.cvtColor(norm01(mean), cv2.COLOR_GRAY2RGB)
    elif metric == "std":
        out = cv2.cvtColor(norm01(std), cv2.COLOR_GRAY2RGB)
    else:  # both
        m = norm01(mean); s = norm01(std)
        out = cv2.merge([s, m, np.zeros_like(m)])
    return Image.fromarray(out)


# ---- СЕГМЕНТАЦИЯ ПО ТЕКСТУРЕ (регион-грoу) ----
def segment_region_texture(pil_img: Image.Image,
                           seed_x: int, seed_y: int,
                           ksize: int = 9,
                           thr_mean: float = 10.0, thr_std: float = 10.0,
                           mask_only: bool = False, alpha: float = 0.35) -> Image.Image:
    """
    Регион-грoу в пространстве локальных текстурных признаков (mean, std).
    Затравка (seed_x, seed_y) задается в координатах исходного изображения.
    Пиксель включается в регион, если |mean-mean_seed|<=thr_mean и |std-std_seed|<=thr_std.
    """
    bgr = pil_to_cv(pil_img)
    h, w = bgr.shape[:2]
    x0 = int(np.clip(seed_x, 0, w - 1))
    y0 = int(np.clip(seed_y, 0, h - 1))

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = int(max(3, ksize) // 2 * 2 + 1)
    mean = cv2.blur(gray, (k, k))
    sqmean = cv2.blur(gray * gray, (k, k))
    var = np.maximum(sqmean - mean * mean, 0.0)
    std = np.sqrt(var)

    m0, s0 = float(mean[y0, x0]), float(std[y0, x0])
    t_m, t_s = float(thr_mean), float(thr_std)

    mask = np.zeros((h, w), np.uint8)
    visited = np.zeros((h, w), np.uint8)

    from collections import deque
    q = deque([(x0, y0)])
    visited[y0, x0] = 1

    while q:
        x, y = q.popleft()
        if abs(float(mean[y, x]) - m0) <= t_m and abs(float(std[y, x]) - s0) <= t_s:
            if mask[y, x] == 255:
                continue
            mask[y, x] = 255
            # 4-соседство
            if x > 0 and not visited[y, x - 1]:
                visited[y, x - 1] = 1; q.append((x - 1, y))
            if x + 1 < w and not visited[y, x + 1]:
                visited[y, x + 1] = 1; q.append((x + 1, y))
            if y > 0 and not visited[y - 1, x]:
                visited[y - 1, x] = 1; q.append((x, y - 1))
            if y + 1 < h and not visited[y + 1, x]:
                visited[y + 1, x] = 1; q.append((x, y + 1))

    if mask_only:
        return Image.fromarray(cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB))

    # прозрачная заливка сегмента поверх исходника
    overlay = bgr.copy()
    overlay[mask == 255] = (0, 255, 255)  # бирюзовый
    out = cv2.addWeighted(overlay, float(alpha), bgr, 1.0 - float(alpha), 0.0)
    return cv_to_pil(out)