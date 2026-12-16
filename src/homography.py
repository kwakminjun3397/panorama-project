import numpy as np


# Coordinate Normalization
def normalize_points(points):

    points = np.asarray(
        points, dtype=np.float64
    )

    # 중심 좌표 계산
    center = points.mean(axis=0)

    # 중심을 원점으로 이동
    shifted = points - center

    # 원점으로부터 평균 거리 계산
    mean_distance = np.linalg.norm(
        shifted, axis=1
    ).mean()

    if mean_distance <= 1e-12:
        raise ValueError(
            "Degenerate point configuration"
        )

    # 평균 거리가 sqrt(2)가 되도록 조정
    s = np.sqrt(2.0) / mean_distance

    # 정규화 변환 행렬
    T = np.array([
        [s, 0, -s * center[0]],
        [0, s, -s * center[1]],
        [0, 0, 1]
    ])

    normalized = shifted * s

    return normalized, T


# DLT Matrix
def build_dlt_matrix(src, dst):

    x, y = src.T
    u, v = dst.T

    ones = np.ones(len(src))

    A = np.zeros(
        (2 * len(src), 9)
    )

    A[0::2, 0:3] = np.column_stack(
        (-x, -y, -ones)
    )

    A[1::2, 3:6] = np.column_stack(
        (-x, -y, -ones)
    )

    A[0::2, 6:9] = np.column_stack(
        (u * x, u * y, u)
    )

    A[1::2, 6:9] = np.column_stack(
        (v * x, v * y, v)
    )

    return A


# Homography Estimation
def estimate_homography(
    src,
    dst,
    normalize=True
):

    src = np.asarray(
        src, dtype=np.float64
    )

    dst = np.asarray(
        dst, dtype=np.float64
    )

    # 대응점 검증
    if (
        src.ndim != 2
        or src.shape[1] != 2
        or src.shape != dst.shape
        or len(src) < 4
    ):
        raise ValueError(
            "Expected at least four point pairs of shape (N, 2)"
        )

    if (
        not np.all(np.isfinite(src))
        or not np.all(np.isfinite(dst))
    ):
        raise ValueError("Points must be finite")

    # 좌표 정규화
    if normalize:

        src_n, T_src = normalize_points(src)

        dst_n, T_dst = normalize_points(dst)

    else:

        src_n = src
        dst_n = dst

        T_src = np.eye(3)
        T_dst = np.eye(3)

    # DLT Matrix 생성
    A = build_dlt_matrix(
        src_n, dst_n
    )

    # SVD를 이용한 Ah = 0 계산
    _, singular_values, Vt = np.linalg.svd(
        A,
        full_matrices=(A.shape[0] < 9)
    )

    # 퇴화된 대응점 검사
    tol = (
        np.finfo(np.float64).eps
        * max(A.shape)
        * singular_values[0]
    )

    if np.count_nonzero(
        singular_values > tol
    ) < 8:
        raise ValueError(
            "Degenerate point configuration"
        )

    # Homography 행렬 생성
    H = Vt[-1].reshape(3, 3)

    if np.linalg.matrix_rank(H) < 3:
        raise ValueError(
            "Singular homography"
        )

    # 원본 좌표계로 복원
    H = (
        np.linalg.inv(T_dst)
        @ H
        @ T_src
    )

    # Homography Scale 정규화
    scale = np.linalg.norm(H)

    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Invalid homography scale")

    if abs(H[2, 2]) > 1e-12 * scale:

        H = H / H[2, 2]

    else:

        H = H / scale

    # 최종 Homography 유효성 검사
    if not np.isfinite(H).all():
        raise ValueError("Non-finite homography")

    if np.linalg.matrix_rank(H) < 3:
        raise ValueError("Degenerate final homography")

    return H


# Point Projection
def project_points(H, points):

    points = np.asarray(
        points, dtype=np.float64
    )

    # 동차 좌표 변환
    homogeneous = np.column_stack(
        (points, np.ones(len(points)))
    )

    # Homography 적용
    projected = homogeneous @ H.T

    w = projected[:, 2]

    result = np.full(
        (len(points), 2),
        np.nan
    )

    # 유효한 동차 좌표 검사
    valid = (
        np.isfinite(projected).all(axis=1)
        & (
            np.abs(w)
            > 1e-12 * np.max(
                np.abs(projected),
                axis=1
            )
        )
    )

    # Cartesian Coordinate 변환
    result[valid] = (
        projected[valid, :2]
        / w[valid, None]
    )

    return result


# Reprojection Error
def reprojection_errors(H, src, dst):

    predicted = project_points(
        H, src
    )

    errors = np.linalg.norm(
        predicted - dst,
        axis=1
    )

    # 유효하지 않은 투영 결과 처리
    errors[~np.isfinite(errors)] = np.inf

    return errors
