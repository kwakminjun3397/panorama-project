import numpy as np

from src.homography import (
    estimate_homography,
    reprojection_errors
)

def valid_image_homography(H, shape_a, shape_b):

    def check(M, source_shape, target_shape):

        h, w = source_shape[:2]
        th, tw = target_shape[:2]

        if min(h, w, th, tw) < 2:
            return False

        corners = np.array([
            [0, 0, 1],
            [w - 1, 0, 1],
            [w - 1, h - 1, 1],
            [0, h - 1, 1]
        ], dtype=np.float64)

        projected = corners @ M.T

        z = projected[:, 2]

        if not np.isfinite(projected).all():
            return False

        # Projective Horizon 검사
        if not (np.all(z > 0) or np.all(z < 0)):
            return False

        # 무한대에 가까운 투영 방지
        if np.min(np.abs(z)) < 0.02 * np.max(np.abs(z)):
            return False

        xy = projected[:, :2] / z[:, None]

        # 수치 안정성을 위한 좌표 이동
        xy = xy - xy[0]

        x, y = xy.T

        # 투영된 이미지의 면적 계산
        area = 0.5 * abs(
            np.dot(x, np.roll(y, -1))
            - np.dot(y, np.roll(x, -1))
        )

        target_area = (tw - 1) * (th - 1)

        area_ratio = area / target_area

        # 지나친 축소 및 확대 방지
        return bool(
            np.isfinite(area_ratio)
            and 0.05 <= area_ratio <= 20
        )

    try:

        # 순방향 및 역방향 모두 검사
        return (
            check(H, shape_a, shape_b)
            and check(
                np.linalg.inv(H),
                shape_b,
                shape_a
            )
        )

    except np.linalg.LinAlgError:

        return False

# 필요한 RANSAC 반복 횟수 계산
def required_iterations(
    inlier_ratio,
    confidence=0.99
):

    if not 0 <= inlier_ratio <= 1:
        raise ValueError("Invalid inlier ratio")

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence")

    p = inlier_ratio ** 4

    if p == 0:
        return np.inf

    if p == 1:
        return 1

    n = (
        np.log1p(-confidence)
        / np.log1p(-p)
    )

    if not np.isfinite(n):
        return np.inf

    return max(1, int(np.ceil(n)))


# RANSAC Homography
def ransac_homography(
    src,
    dst,
    iterations=500,
    threshold=3.0,
    normalize=True,
    refit=True,
    seed=42,
    confidence=0.99,
    image_shapes=None
):

    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)

    # 1. 입력값 검증
    if (
        src.ndim != 2
        or src.shape[1] != 2
        or src.shape != dst.shape
        or len(src) < 4
    ):
        raise ValueError(
            "Expected at least four point pairs"
        )

    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Points must be finite")

    if (
        not isinstance(iterations, (int, np.integer))
        or iterations < 1
    ):
        raise ValueError("Invalid iterations")

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid threshold")

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence")

    # 2. 난수 생성기 및 초기값 설정
    rng = np.random.default_rng(seed)

    best_H = None
    best_mask = None
    best_count = 0
    best_error = np.inf

    valid_models = 0

    # Random Sampling
    for _ in range(iterations):

        sample = rng.choice(
            len(src),
            size=4,
            replace=False
        )

        # 4-point Homography 계산
        try:

            H = estimate_homography(
                src[sample],
                dst[sample],
                normalize=normalize
            )

        except (ValueError, np.linalg.LinAlgError):
            continue

        # 기하학적으로 유효하지 않은 모델 제외
        if image_shapes is not None:

            if not valid_image_homography(
                H,
                image_shapes[0],
                image_shapes[1]
            ):
                continue

        
        valid_models += 1

        # Reprojection Error 및 Inlier
        errors = reprojection_errors(
            H, src, dst
        )

        mask = errors <= threshold

        count = int(mask.sum())

        if count < 4:
            continue

        mean_error = float(
            errors[mask].mean()
        )

        # Best Model Selection
        if (
            count > best_count
            or (
                count == best_count
                and mean_error < best_error
            )
        ):

            best_H = H
            best_mask = mask
            best_count = count
            best_error = mean_error

    # 유효한 Homography가 없는 경우
    if best_H is None:
        raise ValueError(
            "RANSAC failed: no valid model"
        )

    H = best_H
    inliers = best_mask
    refit_success = False

    # All-inlier Homography Refitting
    if refit:

        try:

            refined_H = estimate_homography(
                src[best_mask],
                dst[best_mask],
                normalize=normalize
            )

            # 새로운 Homography 기준 Inlier 재계산
            refined_mask = (
                reprojection_errors(
                    refined_H, src, dst
                ) <= threshold
            )

            if (
                refined_mask.sum() >= 4
                and (
                    image_shapes is None
                    or valid_image_homography(
                        refined_H,
                        image_shapes[0],
                        image_shapes[1]
                    )
                )
            ):

                H = refined_H
                inliers = refined_mask
                refit_success = True

        except (ValueError, np.linalg.LinAlgError):

            # Refitting 실패 시 기존 모델 유지
            pass

    # 최종 오차 및 통계 계산
    errors = reprojection_errors(
        H, src, dst
    )

    count = int(inliers.sum())

    ratio = count / len(src)

    stats = {
        "iterations": int(iterations),
        "valid_models": valid_models,
        "sample_inlier_count": best_count,
        "inlier_count": count,
        "inlier_ratio": ratio,
        "mean_inlier_error": float(
            errors[inliers].mean()
        ),
        "required_iterations": required_iterations(
            ratio, confidence
        ),
        "refit_success": refit_success
    }

    return H, inliers, stats
