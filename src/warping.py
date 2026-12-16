import numpy as np

from src.homography import project_points


# Panorama Canvas 계산
def compute_canvas(
    images,
    transforms,
    max_pixels=20_000_000
):

    if len(images) == 0 or len(images) != len(transforms):
        raise ValueError("Invalid images or transforms")

    corners = []

    for i, (image, H) in enumerate(zip(images, transforms)):

        h, w = image.shape[:2]

        H = np.asarray(H, dtype=np.float64)

        xy = np.array([
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1]
        ], dtype=np.float64)

        # 투영 과정에서 무한대 영역 발생 여부 검사
        z = np.column_stack(
            (xy, np.ones(4))
        ) @ H[2]

        print(f"Frame {i} corner denominators: {z}")

        if not (np.all(z > 0) or np.all(z < 0)):

            print(f"Invalid transform for frame {i}:")
            print(H)

            raise ValueError(
                f"Frame {i} crosses projective horizon"
            )

        warped = project_points(H, xy)

        if not np.isfinite(warped).all():
            raise ValueError("Invalid projected corners")

        corners.append(warped)

    corners = np.concatenate(corners)

    xmin, ymin = map(
        int, np.floor(corners.min(axis=0))
    )

    xmax, ymax = map(
        int, np.ceil(corners.max(axis=0))
    )

    width = xmax - xmin + 1
    height = ymax - ymin + 1

    # 잘못된 Homography에 의한 메모리 오류 방지
    if width * height > max_pixels:
        raise ValueError(
            "Canvas too large; check homographies"
        )

    # 음수 좌표를 Canvas 내부 좌표로 이동
    T = np.array([
        [1, 0, -xmin],
        [0, 1, -ymin],
        [0, 0, 1]
    ], dtype=np.float64)

    canvas_transforms = np.stack([
        T @ H for H in transforms
    ])

    return (height, width), canvas_transforms, T


# Bilinear Interpolation
def bilinear_sample(image, x, y):

    h, w = image.shape[:2]

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)

    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    a = (x - x0)[:, None]
    b = (y - y0)[:, None]

    values = (
        (1 - a) * (1 - b) * image[y0, x0]
        + a * (1 - b) * image[y0, x1]
        + (1 - a) * b * image[y1, x0]
        + a * b * image[y1, x1]
    )

    return values


# Inverse Warping
def inverse_warp(
    image,
    H,
    canvas_shape,
    interpolation="bilinear"
):

    h, w, c = image.shape
    out_h, out_w = canvas_shape

    output = np.zeros(
        (out_h, out_w, c)
    )

    mask = np.zeros(
        (out_h, out_w),
        dtype=bool
    )

    H_inv = np.linalg.inv(H)

    xs = np.arange(
        out_w, dtype=np.float64
    )

    # 출력 이미지의 각 행을 역매핑
    for y in range(out_h):

        points = np.column_stack(
            (xs, np.full(out_w, y))
        )

        projected = project_points(
            H_inv, points
        )

        src_x, src_y = projected.T

        # 원본 이미지 범위 검사
        valid = (
            np.isfinite(projected).all(axis=1)
            & (src_x >= -1e-9)
            & (src_x <= w - 1 + 1e-9)
            & (src_y >= -1e-9)
            & (src_y <= h - 1 + 1e-9)
        )

        x = np.clip(
            src_x[valid], 0, w - 1
        )

        sy = np.clip(
            src_y[valid], 0, h - 1
        )

        # Nearest Neighbor
        if interpolation == "nearest":

            xi = np.floor(x + 0.5).astype(int)
            yi = np.floor(sy + 0.5).astype(int)

            values = image[yi, xi]

        # Bilinear Interpolation
        else:

            values = bilinear_sample(
                image, x, sy
            )

        output[y, valid] = values
        mask[y] = valid

    return output, mask


# Forward Warping
def forward_warp(
    image,
    H,
    canvas_shape,
    interpolation="nearest"
):

    h, w, c = image.shape
    out_h, out_w = canvas_shape

    output = np.zeros(
        (out_h, out_w, c)
    )

    weights = np.zeros(
        (out_h, out_w)
    )

    xs = np.arange(
        w, dtype=np.float64
    )

    # 출력 이미지에 픽셀값 및 가중치 누적
    def add(x, y, weight, values):

        valid = (
            (x >= 0)
            & (x < out_w)
            & (y >= 0)
            & (y < out_h)
            & (weight > 0)
        )

        x = x[valid]
        y = y[valid]
        weight = weight[valid]

        np.add.at(
            output,
            (y, x),
            values[valid] * weight[:, None]
        )

        np.add.at(
            weights,
            (y, x),
            weight
        )

    # 원본 이미지의 각 행을 순방향 매핑
    for row in range(h):

        points = np.column_stack(
            (xs, np.full(w, row))
        )

        projected = project_points(
            H, points
        )

        x, y = projected.T

        valid = (
            np.isfinite(projected).all(axis=1)
            & (x >= -1)
            & (x <= out_w)
            & (y >= -1)
            & (y <= out_h)
        )

        x = x[valid]
        y = y[valid]

        values = image[row, valid]

        # Forward + Nearest Neighbor
        if interpolation == "nearest":

            xi = np.floor(x + 0.5).astype(int)
            yi = np.floor(y + 0.5).astype(int)

            add(
                xi,
                yi,
                np.ones(len(x)),
                values
            )

        # Forward + Bilinear Splatting
        else:

            x0 = np.floor(x).astype(int)
            y0 = np.floor(y).astype(int)

            a = x - x0
            b = y - y0

            add(
                x0, y0,
                (1 - a) * (1 - b),
                values
            )

            add(
                x0 + 1, y0,
                a * (1 - b),
                values
            )

            add(
                x0, y0 + 1,
                (1 - a) * b,
                values
            )

            add(
                x0 + 1, y0 + 1,
                a * b,
                values
            )

    # 실제 픽셀값이 할당된 영역
    mask = weights > 0

    # 여러 픽셀이 겹치는 경우 가중 평균
    output[mask] /= weights[mask, None]

    return output, mask


# Image Warping 통합
def warp_image(
    image,
    H,
    canvas_shape,
    method="inverse",
    interpolation="bilinear"
):

    image = np.asarray(
        image, dtype=np.float64
    )

    gray = image.ndim == 2

    # Grayscale 이미지 지원
    if gray:
        image = image[:, :, None]

    if image.ndim != 3 or min(image.shape) == 0:
        raise ValueError("Invalid image")

    if interpolation not in (
        "nearest", "bilinear"
    ):
        raise ValueError("Invalid interpolation")

    H = np.asarray(
        H, dtype=np.float64
    )

    if method == "inverse":

        result, mask = inverse_warp(
            image,
            H,
            canvas_shape,
            interpolation
        )

    elif method == "forward":

        result, mask = forward_warp(
            image,
            H,
            canvas_shape,
            interpolation
        )

    else:

        raise ValueError("Invalid warp method")

    # Grayscale 이미지의 기존 차원 복원
    if gray:
        result = result[:, :, 0]

    return result, mask


# Hole 개수 계산
def count_holes(mask, expected_mask):

    holes = expected_mask & ~mask

    return int(np.count_nonzero(holes))
