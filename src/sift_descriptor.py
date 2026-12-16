import numpy as np

from src.filters import (
    image_gradient,
    gradient_magnitude,
    gradient_orientation
)

from src.sift_detector import build_gaussian_pyramid


# Gradient
def compute_gradients(image):

    ix, iy = image_gradient(image)

    return (
        gradient_magnitude(ix, iy),
        gradient_orientation(ix, iy)
    )


# Scale-dependent Window
def scale_window(
    magnitude,
    orientation,
    x,
    y,
    step,
    angle=0.0
):

    offsets = (
        np.arange(16, dtype=np.float64) - 7.5
    ) * step

    u, v = np.meshgrid(offsets, offsets)

    theta = np.deg2rad(angle)

    c = np.cos(theta)
    s = np.sin(theta)

    xs = x + c * u - s * v
    ys = y + s * u + c * v

    h, w = magnitude.shape

    # 이미지 경계 검사
    if (
        xs.min() < 0
        or xs.max() > w - 1
        or ys.min() < 0
        or ys.max() > h - 1
    ):
        return None

    # Nearest Neighbor Sampling
    xi = np.floor(xs + 0.5).astype(int)
    yi = np.floor(ys + 0.5).astype(int)

    mag = magnitude[yi, xi]

    ori = (
        orientation[yi, xi] - angle
    ) % 360.0

    return mag, ori

# Improvement 1.
# Lecture 3 - Bilinear Interpolation

def interpolate_gradient(
    magnitude, orientation, x, y
):

    h, w = magnitude.shape

    # 이미지 경계 처리
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)

    # 주변 4개 픽셀
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)

    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    dx = x - x0
    dy = y - y0

    # Bilinear Interpolation 가중치
    neighbors = [
        (x0, y0, (1-dx)*(1-dy)),
        (x1, y0, dx*(1-dy)),
        (x0, y1, (1-dx)*dy),
        (x1, y1, dx*dy)
    ]

    gx = np.zeros_like(x, dtype=float)
    gy = np.zeros_like(y, dtype=float)

    # Gradient x, y 성분 보간
    for xn, yn, weight in neighbors:

        mag = magnitude[yn, xn]

        theta = np.deg2rad(
            orientation[yn, xn]
        )

        gx += weight * mag * np.cos(theta)
        gy += weight * mag * np.sin(theta)

    # Magnitude 및 Orientation 복원
    mag = np.hypot(gx, gy)

    ori = np.degrees(
        np.arctan2(gy, gx)
    ) % 360.0

    return mag, ori


def scale_window_bilinear(
    magnitude,
    orientation,
    x,
    y,
    step,
    angle=0.0
):

    # 16x16 Window
    offsets = (
        np.arange(16) - 7.5
    ) * step

    dx, dy = np.meshgrid(
        offsets, offsets
    )

    # 기존 scale_window와 동일한 좌표 계산
    theta = np.deg2rad(angle)
    c = np.cos(theta)
    s = np.sin(theta)

    sample_x = x + c * dx - s * dy
    sample_y = y + s * dx + c * dy

    h, w = magnitude.shape

    # 기존 Nearest Neighbor와 동일한 실수 좌표 경계 검사
    if (
        sample_x.min() < 0
        or sample_x.max() > w - 1
        or sample_y.min() < 0
        or sample_y.max() > h - 1
    ):
        return None

    # Improvement: Bilinear Sampling
    mag, ori = interpolate_gradient(
        magnitude,
        orientation,
        sample_x,
        sample_y
    )

    # 기준 방향을 0도로 이동
    ori = (ori - angle) % 360.0

    return mag, ori



# Orientation Histogram
def orientation_histogram(
    magnitude,
    orientation
):

    bins = np.floor(
        orientation.ravel() / 10.0 + 0.5
    ).astype(int) % 36

    histogram = np.bincount(
        bins,
        weights=magnitude.ravel(),
        minlength=36
    )

    return histogram


# Dominant Orientation
def dominant_orientation(histogram):

    if histogram is None or histogram.sum() <= 1e-12:
        return None

    return float(
        np.argmax(histogram) * 10.0
    )


# Cell Histogram
def descriptor_histograms(
    magnitude,
    orientation
):

    histograms = np.zeros(
        (4, 4, 8),
        dtype=np.float64
    )

    for cy in range(4):

        for cx in range(4):

            sy = slice(cy * 4, (cy + 1) * 4)
            sx = slice(cx * 4, (cx + 1) * 4)

            mag = magnitude[sy, sx].ravel()
            ori = orientation[sy, sx].ravel()

            bins = np.floor(
                ori / 45.0 + 0.5
            ).astype(int) % 8

            histograms[cy, cx] = np.bincount(
                bins,
                weights=mag,
                minlength=8
            )

    return histograms.reshape(128)


# L2 Normalization
def normalize_descriptor(descriptor):

    norm = np.linalg.norm(descriptor)

    if not np.isfinite(norm) or norm <= 1e-12:
        return None

    return descriptor / norm

# Improvement 2.
# Lecture 4 - Gaussian Weighting

def build_descriptor(
    magnitude,
    orientation,
    gaussian_weight=False
):

    if gaussian_weight:

        # 16x16 Window 중심 좌표
        coordinates = (
            np.arange(16) - 7.5
        )

        x, y = np.meshgrid(
            coordinates, coordinates
        )

        sigma = 8.0

        weights = np.exp(
            -(x**2 + y**2)
            / (2 * sigma**2)
        )

        # Gradient Magnitude에
        # Gaussian 가중치 적용
        magnitude = magnitude * weights

    # 기존 Lecture 6 방식
    descriptor = descriptor_histograms(
        magnitude,
        orientation
    )

    return normalize_descriptor(descriptor)


# Full SIFT Descriptor
def describe_sift(
    image,
    points,
    scales=None,
    sigma0=1.6,
    num_scales=3,
    num_octaves=2,
    bilinear=False,
    gaussian_weight=False
):

    # Window Sampling Method
    sample_window = (
        scale_window_bilinear
        if bilinear
        else scale_window
    )

    image = np.asarray(
        image, dtype=np.float64
    )

    points = np.asarray(
        points, dtype=np.float64
    ).reshape(-1, 2)

    # Harris: Fixed Scale
    if scales is None:

        scales = np.full(
            len(points), sigma0
        )

    scales = np.asarray(
        scales, dtype=np.float64
    )

    if scales.shape != (len(points),):
        raise ValueError("Invalid scale shape")

    if (
        not np.isfinite(scales).all()
        or np.any(scales <= 0)
    ):
        raise ValueError("Invalid scales")

    if len(points) == 0:

        return (
            np.empty((0, 128)),
            np.empty(0),
            np.empty(0, dtype=np.int64)
        )

    # Gaussian Scale Space
    pyramid = build_gaussian_pyramid(
        image,
        num_octaves=num_octaves,
        num_scales=num_scales,
        sigma0=sigma0
    )

    # 동일 Scale의 Gradient 재사용
    cache = {}

    descriptors = []
    angles = []
    valid_indices = []

    for i, ((x, y), sigma) in enumerate(
        zip(points, scales)
    ):

        if not np.isfinite([x, y]).all():
            continue

        # 1. Scale에 대응하는 Octave 및 Layer
        level = int(np.rint(
            num_scales * np.log2(sigma / sigma0)
        ))

        octave = max(
            0, (level - 1) // num_scales
        )

        layer = level - octave * num_scales

        if not (
            0 <= octave < num_octaves
            and 0 <= layer <= num_scales
        ):
            raise ValueError(
                "Scale outside Gaussian pyramid"
            )

        factor = 2 ** octave

        step = sigma / (factor * sigma0)

        key = (octave, layer)

        # 2. 선택된 Gaussian 이미지의 Gradient
        if key not in cache:

            cache[key] = compute_gradients(
                pyramid[octave][layer]
            )

        magnitude, orientation = cache[key]

        # 원본 좌표 -> Octave 좌표
        x = x / factor
        y = y / factor

        # 3. 16x16 Orientation Window
        patch = sample_window(
            magnitude,
            orientation,
            x,
            y,
            step
        )

        if patch is None:
            continue

        # 4. Dominant Orientation
        histogram = orientation_histogram(
            *patch
        )

        angle = dominant_orientation(
            histogram
        )

        if angle is None:
            continue

        # 5. Rotated Descriptor Window
        patch = sample_window(
            magnitude,
            orientation,
            x,
            y,
            step,
            angle
        )

        if patch is None:
            continue

        # 6. 128D Descriptor 및 L2 Normalization
        descriptor = build_descriptor(
            *patch,
            gaussian_weight=gaussian_weight
        )

        if descriptor is None:
            continue

        descriptors.append(descriptor)
        angles.append(angle)
        valid_indices.append(i)

    return (
        np.asarray(
            descriptors,
            dtype=np.float64
        ).reshape(-1, 128),

        np.asarray(
            angles,
            dtype=np.float64
        ),

        np.asarray(
            valid_indices,
            dtype=np.int64
        )
    )
