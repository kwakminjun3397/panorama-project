import numpy as np


# Homography Chaining
def chain_homographies(
    pairwise_homographies,
    reference_index=0
):

    # 1. 인접 이미지 Homography 배열 변환
    pairwise = [
        np.asarray(H, dtype=np.float64)
        for H in pairwise_homographies
    ]

    # 전체 이미지 개수
    n = len(pairwise) + 1

    # 기준 이미지 인덱스 검사
    if (
        not isinstance(
            reference_index, (int, np.integer)
        )
        or not 0 <= reference_index < n
    ):
        raise ValueError(
            "Invalid reference index"
        )

    # Homography 유효성 검사
    for H in pairwise:

        if (
            H.shape != (3, 3)
            or not np.isfinite(H).all()
            or np.linalg.matrix_rank(H) < 3
        ):
            raise ValueError(
                "Invalid pairwise homography"
            )

    # Homography Scale 정규화
    def normalize(H):

        scale = np.linalg.norm(H)

        if not np.isfinite(scale) or scale == 0:
            raise ValueError(
                "Invalid chained homography"
            )

        if abs(H[2, 2]) > 1e-12 * scale:
            return H / H[2, 2]

        return H / scale

    # 2. 기준 이미지 Homography 설정
    transforms = [None] * n

    transforms[reference_index] = np.eye(3)

    # 3. 기준 이미지 왼쪽의 Homography 연결
    for i in range(reference_index - 1, -1, -1):

        H = (
            transforms[i + 1]
            @ pairwise[i]
        )

        transforms[i] = normalize(H)

    # 4. 기준 이미지 오른쪽의 Homography 연결
    for i in range(
        reference_index + 1, n
    ):

        H = (
            transforms[i - 1]
            @ np.linalg.inv(pairwise[i - 1])
        )

        transforms[i] = normalize(H)

    return np.stack(transforms)
