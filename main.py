import numpy as np
import cv2
import matplotlib.pyplot as plt

from src.filters import (
    gaussian_kernel,
    convolve2d,
    gaussian_blur,
    image_gradient,
    gradient_magnitude,
    gradient_orientation
)


# 기존 개발 환경 확인 코드
print("Computer Vision Term Project")
print("Python 실행 성공!")
print("NumPy 버전:", np.__version__)
print("OpenCV 버전:", cv2.__version__)


# STEP 2-1, 2-2. 이미지 불러오기 및 Grayscale 변환
def load_image(path):

    image = cv2.imread(path)

    if image is None:
        raise FileNotFoundError(path)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = gray.astype(np.float64) / 255.0

    return rgb, gray


def main():

    # STEP 2-1, 2-2. 이미지 불러오기
    rgb, gray = load_image("data/set1/frame_000.jpg")

    print("\n===== Image Information =====")
    print("RGB shape:", rgb.shape)
    print("Gray shape:", gray.shape)
    print("Gray dtype:", gray.dtype)
    print("Gray range:", gray.min(), gray.max())


    # STEP 2-3. Gaussian Kernel
    kernel = gaussian_kernel(3, 1.0)

    print("\n===== Gaussian Kernel =====")
    print(kernel)
    print("Kernel shape:", kernel.shape)
    print("Kernel sum:", kernel.sum())


    # STEP 2-4. Convolution
    filtered_image = convolve2d(gray, kernel)

    print("\n===== Convolution =====")
    print("Input shape:", gray.shape)
    print("Output shape:", filtered_image.shape)
    print("Minimum:", filtered_image.min())
    print("Maximum:", filtered_image.max())


    # STEP 2-5. Gaussian Blur
    blurred = gaussian_blur(gray, size=7, sigma=1.0)

    print("\n===== Gaussian Blur =====")
    print("Blurred shape:", blurred.shape)
    print("Blurred range:", blurred.min(), blurred.max())


    # STEP 2-6. Image Gradient
    ix, iy = image_gradient(blurred)

    print("\n===== Image Gradient =====")
    print("Gradient X shape:", ix.shape)
    print("Gradient Y shape:", iy.shape)
    print("Gradient X range:", ix.min(), ix.max())
    print("Gradient Y range:", iy.min(), iy.max())


    # STEP 2-7. Gradient Magnitude
    magnitude = gradient_magnitude(ix, iy)

    print("\n===== Gradient Magnitude =====")
    print("Magnitude shape:", magnitude.shape)
    print("Magnitude range:", magnitude.min(), magnitude.max())


    # STEP 2-8. Gradient Orientation
    orientation = gradient_orientation(ix, iy)

    print("\n===== Gradient Orientation =====")
    print("Orientation shape:", orientation.shape)
    print("Orientation range:", orientation.min(), orientation.max())


    # STEP 2-9. 결과 시각화
    plt.figure(figsize=(18, 9))

    # 1. Original Image
    plt.subplot(2, 4, 1)
    plt.imshow(rgb)
    plt.title("Original")
    plt.axis("off")

    # 2. Grayscale
    plt.subplot(2, 4, 2)
    plt.imshow(gray, cmap="gray", vmin=0, vmax=1)
    plt.title("Grayscale")
    plt.axis("off")

    # 3. Convolution
    plt.subplot(2, 4, 3)
    plt.imshow(filtered_image, cmap="gray", vmin=0, vmax=1)
    plt.title("Convolution")
    plt.axis("off")

    # 4. Gaussian Blur
    plt.subplot(2, 4, 4)
    plt.imshow(blurred, cmap="gray", vmin=0, vmax=1)
    plt.title("Gaussian Blur")
    plt.axis("off")

    # Gradient X, Y에 동일한 시각화 범위 적용
    limit = max(
        np.abs(ix).max(),
        np.abs(iy).max(),
        1e-12
    )

    # 5. Gradient X
    plt.subplot(2, 4, 5)
    plt.imshow(ix, cmap="gray", vmin=-limit, vmax=limit)
    plt.title("Gradient X")
    plt.axis("off")

    # 6. Gradient Y
    plt.subplot(2, 4, 6)
    plt.imshow(iy, cmap="gray", vmin=-limit, vmax=limit)
    plt.title("Gradient Y")
    plt.axis("off")

    # 7. Gradient Magnitude
    plt.subplot(2, 4, 7)
    plt.imshow(magnitude, cmap="gray", vmin=0)
    plt.title("Gradient Magnitude")
    plt.axis("off")

    # 8. Gradient Orientation
    plt.subplot(2, 4, 8)

    visible_orientation = np.ma.masked_where(
        magnitude <= 1e-12, orientation
    )

    plt.imshow(
        visible_orientation,
        cmap="hsv",
        vmin=0,
        vmax=360
    )

    plt.title("Gradient Orientation")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    import argparse

    from src.panorama import run_set

    parser = argparse.ArgumentParser(
        description="Computer Vision Term Project"
    )

    parser.add_argument(
        "--set",
        type=int,
        choices=[1, 2],
        default=None
    )

    args = parser.parse_args()

    if args.set is None:

        # 기존 main 함수 실행
        main()

    else:

        # Panorama Pipeline 실행
        run_set(args.set)