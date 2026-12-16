import numpy as np



# Overlap Detection 및 Alpha Map 생성
def build_alpha_map(
    mask_a,
    mask_b,
    band_width=None,
    a_on_left=None
):

    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)

    if (
        mask_a.ndim != 2
        or mask_a.shape != mask_b.shape
    ):
        raise ValueError("Invalid mask shapes")

    if band_width is not None:

        if not np.isfinite(band_width) or band_width < 0:
            raise ValueError("Invalid band width")

    # 1. 두 이미지의 좌우 위치 확인
    if a_on_left is None:

        cols_a = np.flatnonzero(
            mask_a.any(axis=0)
        )

        cols_b = np.flatnonzero(
            mask_b.any(axis=0)
        )

        a_on_left = (
            len(cols_a) == 0
            or len(cols_b) == 0
            or int(cols_a[0]) + int(cols_a[-1])
            <= int(cols_b[0]) + int(cols_b[-1])
        )

    # 2. Alpha Map 초기화
    alpha = mask_a.astype(np.float64)

    # 3. 행 단위 중첩 영역 처리
    for y in range(mask_a.shape[0]):

        # 중첩 영역 좌표 추출
        xs = np.flatnonzero(
            mask_a[y] & mask_b[y]
        )

        if len(xs) == 0:
            continue

        # 중첩 영역 중심
        center = (xs[0] + xs[-1]) / 2.0

        # Hard Seam
        if band_width == 0:

            values = (
                xs <= center
            ).astype(np.float64)

        else:

            # 전체 중첩 영역 혼합
            if band_width is None:

                width = float(
                    xs[-1] - xs[0]
                )

            # 지정된 Band Width 적용
            else:

                width = float(band_width)

            if width == 0:

                values = np.full(
                    len(xs), 0.5
                )

            else:

                # Alpha 값 선형 감소
                values = np.clip(
                    0.5 - (xs - center) / width,
                    0,
                    1
                )

        # 이미지의 좌우 방향에 따라 Alpha 설정
        alpha[y, xs] = (
            values if a_on_left
            else 1 - values
        )

    return alpha


# Alpha Blending
def alpha_blend(
    image_a,
    mask_a,
    image_b,
    mask_b,
    band_width=None,
    a_on_left=None
):

    image_a = np.asarray(image_a)
    image_b = np.asarray(image_b)

    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)

    # 입력 크기 검증
    if (
        image_a.ndim not in (2, 3)
        or image_a.shape != image_b.shape
        or image_a.shape[:2] != mask_a.shape
        or mask_a.shape != mask_b.shape
    ):
        raise ValueError(
            "Image and mask shapes must match"
        )

    # 1. Alpha Map 생성
    alpha = build_alpha_map(
        mask_a,
        mask_b,
        band_width,
        a_on_left
    )

    # 2. 출력 이미지 및 유효 영역 생성
    result = np.zeros(
        image_a.shape,
        dtype=np.float64
    )

    union = mask_a | mask_b

    # 3. 행 단위 Blending
    for y in range(mask_a.shape[0]):

        only_a = mask_a[y] & ~mask_b[y]

        only_b = mask_b[y] & ~mask_a[y]

        overlap = mask_a[y] & mask_b[y]

        # 이미지 A만 존재하는 영역
        result[y, only_a] = image_a[y, only_a]

        # 이미지 B만 존재하는 영역
        result[y, only_b] = image_b[y, only_b]

        # 중첩 영역 Alpha 추출
        a = alpha[y, overlap]

        # RGB 이미지의 채널 차원 처리
        if image_a.ndim == 3:
            a = a[:, None]

        # Alpha Blending
        result[y, overlap] = (
            a * image_a[y, overlap]
            + (1 - a) * image_b[y, overlap]
        )

    return result, union, alpha
