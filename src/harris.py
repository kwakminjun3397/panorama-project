import numpy as np

from src.filters import (
    image_gradient,
    gaussian_blur
)


# Structure Tensor
def structure_tensor(image, size=7, sigma=1.0):

    ix, iy = image_gradient(image)

    ixx = ix ** 2
    iyy = iy ** 2
    ixy = ix * iy

    sxx = gaussian_blur(ixx, size, sigma)
    syy = gaussian_blur(iyy, size, sigma)
    sxy = gaussian_blur(ixy, size, sigma)

    return sxx, syy, sxy


# Harris Response
def harris_response(image, k=0.04, size=7, sigma=1.0):

    sxx, syy, sxy = structure_tensor(
        image, size, sigma
    )

    det = sxx * syy - sxy ** 2

    trace = sxx + syy

    response = det - k * trace ** 2

    return response


# Harris Threshold
def harris_threshold(response, threshold_rel=0.01):

    if not 0 <= threshold_rel <= 1:
        raise ValueError("threshold_rel must be between 0 and 1")

    max_response = np.max(response)

    if max_response <= 0:
        return np.zeros_like(response, dtype=bool)

    threshold = threshold_rel * max_response

    candidates = response > threshold

    return candidates


# Non-Maximum Suppression
def non_maximum_suppression(
    response,
    candidates,
    radius=3,
    max_points=None
):

    if not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("radius must be a non-negative integer")

    if max_points is not None:
        if not isinstance(max_points, (int, np.integer)) or max_points < 0:
            raise ValueError("max_points must be a non-negative integer")

    if response.ndim != 2 or response.shape != candidates.shape:
        raise ValueError("Invalid response or candidate shape")

    h, w = response.shape

    ys, xs = np.nonzero(candidates)

    order = np.argsort(
        -response[ys, xs],
        kind="stable"
    )

    suppressed = np.zeros((h, w), dtype=bool)

    points = []
    scores = []

    for i in order:

        if max_points is not None:
            if len(points) >= max_points:
                break

        y = ys[i]
        x = xs[i]

        if suppressed[y, x]:
            continue

        points.append((x, y))
        scores.append(response[y, x])

        y_min = max(0, y - radius)
        y_max = min(h, y + radius + 1)

        x_min = max(0, x - radius)
        x_max = min(w, x + radius + 1)

        suppressed[y_min:y_max, x_min:x_max] = True

    points = np.asarray(
        points, dtype=np.int64
    ).reshape(-1, 2)

    scores = np.asarray(
        scores, dtype=np.float64
    )

    return points, scores


# Harris Corner Detector
def detect_harris(
    image,
    k=0.04,
    size=7,
    sigma=1.0,
    threshold_rel=0.01,
    nms_radius=3,
    max_points=1000
):

    response = harris_response(
        image,
        k=k,
        size=size,
        sigma=sigma
    )

    candidates = harris_threshold(
        response,
        threshold_rel=threshold_rel
    )

    points, scores = non_maximum_suppression(
        response,
        candidates,
        radius=nms_radius,
        max_points=max_points
    )

    return points, scores
