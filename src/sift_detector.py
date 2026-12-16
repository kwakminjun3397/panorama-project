import numpy as np

from src.filters import gaussian_blur


# Gaussian Blur 보조 함수
def blur_at_sigma(image, sigma):

    if sigma <= 1e-12:
        return image.copy()

    # 표준편차에 따른 커널 크기 결정
    size = 2 * int(np.ceil(3 * sigma)) + 1

    return gaussian_blur(image, size, sigma)


# Downsampling
def downsample(image):

    # 가로 및 세로 해상도를 절반으로 감소
    return image[::2, ::2].copy()


# Gaussian Scale Space
def build_gaussian_pyramid(
    image,
    num_octaves=2,
    num_scales=3,
    sigma0=1.6,
    input_sigma=0.5
):

    # 1. 입력 이미지 검증
    image = np.asarray(image, dtype=np.float64)

    if (
        image.ndim != 2
        or min(image.shape) < 3
        or not np.all(np.isfinite(image))
    ):
        raise ValueError(
            "Expected a finite 2D grayscale image"
        )

    # 2. 파라미터 검증
    if (
        not isinstance(num_octaves, (int, np.integer))
        or num_octaves < 2
    ):
        raise ValueError(
            "num_octaves must be an integer >= 2"
        )

    if (
        not isinstance(num_scales, (int, np.integer))
        or num_scales < 1
    ):
        raise ValueError(
            "num_scales must be a positive integer"
        )

    if (
        not np.isfinite(sigma0)
        or not np.isfinite(input_sigma)
        or not 0 <= input_sigma <= sigma0
        or sigma0 <= 0
    ):
        raise ValueError("Invalid sigma values")

    # 3. Scale 간 표준편차 증가 비율
    k = 2 ** (1.0 / num_scales)

    # 4. 최초 Base Image 생성
    initial_sigma = np.sqrt(
        sigma0**2 - input_sigma**2
    )

    base = blur_at_sigma(
        image, initial_sigma
    )

    gaussian_pyramid = []

    # 5. Octave 생성
    for octave in range(num_octaves):

        if min(base.shape) < 3:
            raise ValueError(
                "Image too small for requested octaves"
            )

        gaussian_images = [base]

        # 6. Octave 내부 Gaussian Scale 생성
        for layer in range(1, num_scales + 3):

            sigma_prev = sigma0 * k ** (layer - 1)

            sigma_target = sigma0 * k ** layer

            # 추가로 적용할 Gaussian Blur 계산
            sigma_diff = np.sqrt(
                sigma_target**2 - sigma_prev**2
            )

            blurred = blur_at_sigma(
                gaussian_images[-1],
                sigma_diff
            )

            gaussian_images.append(blurred)

        gaussian_pyramid.append(
            gaussian_images
        )

        # 7. 다음 Octave의 Base Image 생성
        if octave + 1 < num_octaves:

            base = downsample(
                gaussian_images[num_scales]
            )

    return gaussian_pyramid


# Difference of Gaussian
def build_dog_pyramid(gaussian_pyramid):

    dog_pyramid = []

    for gaussian_images in gaussian_pyramid:

        dog_images = []

        for layer in range(
            len(gaussian_images) - 1
        ):

            dog = (
                gaussian_images[layer + 1]
                - gaussian_images[layer]
            )

            dog_images.append(dog)

        dog_pyramid.append(
            np.stack(dog_images)
        )

    return dog_pyramid


# 26-neighbor Extrema Detection
def find_dog_extrema(dog):

    # DoG 배열 크기
    d, h, w = dog.shape

    # 극값 검출 결과 저장
    extrema = np.zeros(
        dog.shape, dtype=bool
    )

    # 26-neighbor 비교가 불가능한 경우
    if min(d, h, w) < 3:
        return extrema

    # 중앙 Scale 및 공간 영역
    center = dog[1:-1, 1:-1, 1:-1]

    # 극댓값 및 극솟값 후보
    is_max = np.ones(
        center.shape, dtype=bool
    )

    is_min = is_max.copy()

    # 26개 주변 픽셀 비교
    for ds in (-1, 0, 1):

        for dy in (-1, 0, 1):

            for dx in (-1, 0, 1):

                # 현재 픽셀은 비교에서 제외
                if ds == dy == dx == 0:
                    continue

                neighbor = dog[
                    1 + ds : d - 1 + ds,
                    1 + dy : h - 1 + dy,
                    1 + dx : w - 1 + dx
                ]

                # 극댓값 조건
                is_max &= center > neighbor

                # 극솟값 조건
                is_min &= center < neighbor

    # 극댓값 또는 극솟값 선택
    extrema[1:-1, 1:-1, 1:-1] = (
        is_max | is_min
    )

    return extrema


# Contrast Threshold
def apply_contrast_threshold(
    dog,
    extrema,
    contrast_threshold=0.01
):

    if (
        not np.isfinite(contrast_threshold)
        or contrast_threshold <= 0
    ):
        raise ValueError(
            "contrast_threshold must be positive and finite"
        )

    # DoG 절댓값을 이용한 임계값 검사
    strong_extrema = extrema & (
        np.abs(dog) >= contrast_threshold
    )

    return strong_extrema


# 원본 이미지 좌표계 변환
def to_original_coordinates(
    xs,
    ys,
    octave,
    layer,
    sigma0,
    num_scales
):

    # Octave의 해상도 감소 비율
    factor = 2 ** octave

    # 원본 이미지 좌표계로 변환
    points = np.column_stack(
        (xs, ys)
    ).astype(np.float64)

    points = points * factor

    # 원본 이미지 기준 특징점 스케일
    scales = (
        sigma0
        * 2 ** (
            layer.astype(np.float64)
            / num_scales
        )
        * factor
    )

    return points, scales


# SIFT Keypoint Detector
def detect_sift(
    image,
    num_octaves=2,
    num_scales=3,
    sigma0=1.6,
    input_sigma=0.5,
    contrast_threshold=0.01,
    max_points=1000
):

    # 최대 특징점 개수 검증
    if max_points is not None:

        if (
            not isinstance(
                max_points, (int, np.integer)
            )
            or max_points < 0
        ):
            raise ValueError("Invalid max_points")

    # 1. Gaussian Pyramid 생성
    gaussian_pyramid = build_gaussian_pyramid(
        image,
        num_octaves=num_octaves,
        num_scales=num_scales,
        sigma0=sigma0,
        input_sigma=input_sigma
    )

    # 2. DoG Pyramid 생성
    dog_pyramid = build_dog_pyramid(
        gaussian_pyramid
    )

    all_points = []
    all_scales = []
    all_scores = []

    # 3. Octave별 특징점 검출
    for octave, dog in enumerate(dog_pyramid):

        # 26-neighbor Extrema
        extrema = find_dog_extrema(dog)

        # Contrast Threshold
        selected = apply_contrast_threshold(
            dog,
            extrema,
            contrast_threshold
        )

        # 특징점 좌표 추출
        layers, ys, xs = np.nonzero(
            selected
        )

        # 원본 이미지 좌표계 변환
        points, scales = to_original_coordinates(
            xs,
            ys,
            octave,
            layers,
            sigma0,
            num_scales
        )

        # 특징점 응답값 계산
        scores = np.abs(
            dog[layers, ys, xs]
        )

        all_points.append(points)
        all_scales.append(scales)
        all_scores.append(scores)

    # 4. 모든 Octave의 특징점 통합
    points = np.concatenate(
        all_points, axis=0
    )

    scales = np.concatenate(
        all_scales
    )

    scores = np.concatenate(
        all_scores
    )

    # 5. 응답값 기준 내림차순 정렬
    order = np.argsort(
        -scores,
        kind="stable"
    )

    # 6. 최대 특징점 개수 제한
    if max_points is not None:
        order = order[:max_points]

    # 7. 최종 특징점 반환
    return (
        points[order],
        scales[order],
        scores[order]
    )
