import numpy as np


# Gaussian Kernel
def gaussian_kernel(size, sigma):

    # 1. 입력값 검증
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")

    # 2. 커널 중심 기준 좌표 생성
    r = size // 2

    x = np.arange(-r, r + 1, dtype=np.float64)

    # 3. 2차원 좌표 생성
    xx, yy = np.meshgrid(x, x)

    # 4. Gaussian 함수 계산
    kernel = np.exp(
        -(xx**2 + yy**2) / (2 * sigma**2)
    )

    # 5. 가중치 정규화
    kernel = kernel / kernel.sum()

    return kernel

# Convolution
def convolve2d(image, kernel, flip=True):

    # 1. 실수형 배열로 변환
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)

    # 2. 이미지와 커널의 크기 확인
    h, w = image.shape
    kh, kw = kernel.shape

    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Kernel size must be odd")

    # 3. 커널 180도 회전
    if flip:
        kernel = kernel[::-1, ::-1]

    # 4. Padding 크기 계산
    pad_h = kh // 2
    pad_w = kw // 2

    # 5. Padding 적용
    padded = np.pad(
        image,
        ((pad_h, pad_h), (pad_w, pad_w)),
        mode="edge"
    )

    # 6. 출력 배열 생성
    output = np.zeros_like(image)

    # 7. Convolution 수행
    for y in range(kh):
        for x in range(kw):

            output += (
                kernel[y, x]
                * padded[y:y+h, x:x+w]
            )

    # 8. 결과 반환
    return output

# Gaussian Blur
def gaussian_blur(image, size, sigma):

    # 1. Gaussian Kernel 생성
    kernel = gaussian_kernel(size, sigma)

    # 2. Convolution 수행
    blurred_image = convolve2d(image, kernel)

    # 3. 결과 반환
    return blurred_image

# Image Gradient
def image_gradient(image):

    # 1. Sobel X Kernel 정의
    kx = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64) / 8.0

    # 2. Sobel Y Kernel 정의
    ky = kx.T

    # 3. 수평 방향 Gradient 계산
    ix = convolve2d(image, kx, flip=False)

    # 4. 수직 방향 Gradient 계산
    iy = convolve2d(image, ky, flip=False)

    # 5. 결과 반환
    return ix, iy

# Gradient Magnitude
def gradient_magnitude(ix, iy):

    magnitude = np.sqrt(ix**2 + iy**2)

    return magnitude

# Gradient Orientation
def gradient_orientation(ix, iy):

    # 1. Gradient 방향 계산 (Radian)
    orientation = np.arctan2(iy, ix)

    # 2. Radian을 Degree로 변환
    orientation = np.degrees(orientation)

    # 3. 각도를 0~360도 범위로 변환
    orientation = orientation % 360.0

    # 4. 부동소수점 반올림 오차 처리
    orientation = np.where(
        orientation >= 360.0, 0.0, orientation
    )

    return orientation