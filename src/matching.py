import numpy as np


# Euclidean Distance Matrix
def compute_distance_matrix(descriptors_a, descriptors_b):

    a = np.asarray(descriptors_a, dtype=np.float64)
    b = np.asarray(descriptors_b, dtype=np.float64)

    # 입력값 검증
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Descriptors must be 2D arrays")

    if a.shape[1] != b.shape[1]:
        raise ValueError("Descriptor dimensions must match")

    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Descriptors must be finite")

    # 거리 행렬 생성
    distances = np.empty(
        (len(a), len(b)),
        dtype=np.float64
    )

    # 각 Descriptor 간 Euclidean Distance 계산
    for i in range(len(a)):

        distances[i] = np.linalg.norm(
            b - a[i],
            axis=1
        )

    return distances


# First and Second Nearest Neighbor
def find_nearest_neighbors(distances):

    # 거리 기준 오름차순 정렬
    indices = np.argsort(
        distances,
        axis=1,
        kind="stable"
    )

    # 가장 가까운 두 Descriptor 선택
    indices = indices[:, :2]

    nearest_distances = np.take_along_axis(
        distances,
        indices,
        axis=1
    )

    return indices, nearest_distances


# Lowe's Ratio Test
def lowe_ratio_test(
    nearest_distances,
    ratio_threshold=0.75
):

    if not 0 < ratio_threshold <= 1:
        raise ValueError("Invalid ratio threshold")

    # 두 번째 최근접 이웃이 없는 경우
    if nearest_distances.shape[1] < 2:

        return np.zeros(
            len(nearest_distances),
            dtype=bool
        )

    d1 = nearest_distances[:, 0]
    d2 = nearest_distances[:, 1]

    # d1 / d2 < ratio_threshold와 동일한 조건
    # 0으로 나누는 문제를 방지함
    valid = d1 < ratio_threshold * d2

    return valid


# Feature Matching
def match_features(
    descriptors_a,
    descriptors_b,
    ratio_threshold=0.75
):

    if ratio_threshold is not None:
        if not 0 < ratio_threshold <= 1:
            raise ValueError("Invalid ratio threshold")

    # 1. Distance Matrix
    distances = compute_distance_matrix(
        descriptors_a,
        descriptors_b
    )

    # 특징점이 없는 경우
    if (
        distances.shape[0] == 0
        or distances.shape[1] == 0
    ):
        return np.empty((0, 2), dtype=np.int64)

    # 2. First and Second Nearest Neighbor
    indices, nearest_distances = find_nearest_neighbors(
        distances
    )

    # 3. Ratio Test
    if ratio_threshold is None:

        # Ratio Test 미적용
        valid = np.ones(
            distances.shape[0],
            dtype=bool
        )

    else:

        valid = lowe_ratio_test(
            nearest_distances,
            ratio_threshold
        )

    # 4. 유효한 대응점 인덱스 추출
    query_indices = np.flatnonzero(valid)

    train_indices = indices[valid, 0]

    # 5. 최종 Match 배열 생성
    matches = np.column_stack(
        (query_indices, train_indices)
    ).astype(np.int64)

    return matches
