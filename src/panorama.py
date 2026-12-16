import json
from pathlib import Path

import cv2
import numpy as np

from src.harris import detect_harris
from src.sift_detector import detect_sift
from src.sift_descriptor import describe_sift
from src.matching import match_features
from src.ransac import ransac_homography
from src.chaining import chain_homographies
from src.warping import compute_canvas, warp_image
from src.blending import alpha_blend


# Image Loading
def load_frames(folder):

    folder = Path(folder)

    paths = sorted([
        p for p in folder.glob("frame_*")
        if p.suffix.lower() in (".jpg", ".png", ".jpeg")
    ])

    if len(paths) < 2:
        raise ValueError(
            f"At least two frames required: {folder}"
        )

    images = []

    for path in paths:

        image = cv2.imread(str(path))

        if image is None:
            raise FileNotFoundError(path)

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        images.append(rgb)

    return images, paths


# Feature Detection and Description
def extract_features(
    image,
    detector="sift"
):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    ).astype(np.float64) / 255.0

    # Harris Detector
    if detector == "harris":

        points, scores = detect_harris(gray)

        scales = None

    # SIFT Detector
    elif detector == "sift":

        points, scales, scores = detect_sift(gray)

    else:

        raise ValueError("Invalid detector")

    # SIFT Descriptor
    descriptors, angles, valid = describe_sift(
        gray,
        points,
        scales=scales
    )

    return {
        "points": points[valid],
        "descriptors": descriptors,
        "angles": angles,
        "scores": scores[valid],
        "scales": (
            scales[valid]
            if scales is not None
            else None
        )
    }

# Feature Matching
def match_pair(
    features_a,
    features_b,
    ratio_threshold=0.75
):

    matches = match_features(
        features_a["descriptors"],
        features_b["descriptors"],
        ratio_threshold=ratio_threshold
    )

    src = features_a["points"][
        matches[:, 0]
    ]

    dst = features_b["points"][
        matches[:, 1]
    ]

    return src, dst, matches


# Pairwise Homography
def estimate_pairwise(
    features,
    ratio_threshold=0.75,
    iterations=500,
    threshold=3.0,
    normalize=True,
    refit=True,
    seed=42,
    image_shapes=None
):

    pairwise = []
    pair_stats = []

    for i in range(len(features) - 1):

        print(f"\nMatching frame {i} -> {i + 1}")

        src, dst, matches = match_pair(
            features[i],
            features[i + 1],
            ratio_threshold
        )

        print("Matches:", len(matches))

        if len(matches) < 4:

            raise ValueError(
                f"Pair {i}-{i + 1}: "
                f"insufficient matches ({len(matches)})"
            )

        try:

            H, inliers, stats = ransac_homography(
                src,
                dst,
                iterations=iterations,
                threshold=threshold,
                normalize=normalize,
                refit=refit,
                seed=seed + i,
                image_shapes=(
                    (image_shapes[i], image_shapes[i + 1])
                    if image_shapes is not None
                    else None
                )
            )

        except (ValueError, np.linalg.LinAlgError) as e:

            raise ValueError(
                f"Pair {i}-{i + 1}: {e}"
            ) from e

        # Homography 검증 정보 출력
        print(f"\nHomography {i} -> {i + 1}:")
        print(H)
        print("Rank:", np.linalg.matrix_rank(H))
        print("Determinant:", np.linalg.det(H))
        print("Condition number:", np.linalg.cond(H))

        pairwise.append(H)

        stats["pair"] = f"{i}-{i + 1}"

        stats["matches"] = len(matches)

        stats["descriptors_a"] = len(
            features[i]["descriptors"]
        )

        stats["descriptors_b"] = len(
            features[i + 1]["descriptors"]
        )

        # JSON에 무한대 값이 기록되는 문제 방지
        if not np.isfinite(stats["required_iterations"]):
            stats["required_iterations"] = None

        pair_stats.append(stats)

        print("Inliers:", stats["inlier_count"])

        print(
            "Inlier ratio:",
            round(stats["inlier_ratio"], 4)
        )

        print(
            "Mean error:",
            round(stats["mean_inlier_error"], 4)
        )

    return pairwise, pair_stats

def choose_reference_frame(images, pairwise):

    best_index = None
    best_transforms = None
    best_area = float("inf")

    for index in range(len(images)):

        try:

            transforms = chain_homographies(
                pairwise,
                reference_index=index
            )

            canvas_shape, _, _ = compute_canvas(
                images,
                transforms
            )

            height, width = canvas_shape

            area = height * width

            print(
                f"Reference {index}: "
                f"{width} x {height}"
            )

            if area < best_area:

                best_area = area
                best_index = index
                best_transforms = transforms

        except (ValueError, np.linalg.LinAlgError):

            print(
                f"Reference {index}: "
                "Invalid canvas"
            )

    if best_index is None:

        raise ValueError(
            "No valid reference frame found"
        )

    print("Selected reference:", best_index)

    return best_index, best_transforms


# Warping and Blending
def render_panorama(
    images,
    transforms,
    method="inverse",
    interpolation="bilinear",
    band_width=None
):

    canvas_shape, canvas_transforms, T = compute_canvas(
        images,
        transforms
    )

    print("\nCanvas shape:", canvas_shape)

    panorama = None
    panorama_mask = None

    for i, image in enumerate(images):

        print(f"Warping frame {i}")

        warped, mask = warp_image(
            image,
            canvas_transforms[i],
            canvas_shape,
            method=method,
            interpolation=interpolation
        )

        if panorama is None:

            panorama = warped
            panorama_mask = mask

        else:

            panorama, panorama_mask, alpha = alpha_blend(
                panorama,
                panorama_mask,
                warped,
                mask,
                band_width=band_width
            )

            del alpha

        del warped, mask

    return (
        panorama,
        panorama_mask,
        canvas_transforms,
        T
    )


# Full Panorama Pipeline
def stitch_panorama(
    images,
    detector="sift",
    ratio_threshold=0.75,
    iterations=500,
    threshold=3.0,
    normalize=True,
    refit=True,
    seed=42,
    reference_index=0,
    method="inverse",
    interpolation="bilinear",
    band_width=None
):

    if len(images) < 2:
        raise ValueError("At least two images required")

    features = []

    # 1. Feature Detection and Description
    for i, image in enumerate(images):

        feature = extract_features(
            image,
            detector=detector
        )

        features.append(feature)

        print(
            f"Frame {i}: "
            f"{len(feature['descriptors'])} descriptors"
        )

    # 2. Feature Matching and Homography
    pairwise, pair_stats = estimate_pairwise(
        features,
        ratio_threshold=ratio_threshold,
        iterations=iterations,
        threshold=threshold,
        normalize=normalize,
        refit=refit,
        seed=seed,
        image_shapes=None
    )

    # 3. Homography Chaining
    transforms = chain_homographies(
        pairwise,
        reference_index=reference_index
    )

    # 4. Warping and Blending
    panorama, mask, canvas_transforms, T = render_panorama(
        images,
        transforms,
        method=method,
        interpolation=interpolation,
        band_width=band_width
    )

    # 5. Statistics
    stats = {
        "num_frames": len(images),
        "descriptor_version": "baseline",
        "detector": detector,
        "ratio_threshold": ratio_threshold,
        "ransac_iterations": iterations,
        "ransac_threshold": threshold,
        "normalize": normalize,
        "refit": refit,
        "seed": seed,
        "reference_index": reference_index,
        "warping_method": method,
        "interpolation": interpolation,
        "band_width": band_width,
        "canvas_height": panorama.shape[0],
        "canvas_width": panorama.shape[1],
        "valid_pixels": int(mask.sum()),
        "pairs": pair_stats,
        "pairwise_homographies": [
            H.tolist() for H in pairwise
        ],
        "chained_homographies": transforms.tolist(),
        "canvas_homographies": canvas_transforms.tolist(),
        "canvas_translation": T.tolist()
    }

    return panorama, mask, stats


# Result Saving
def save_results(
    panorama,
    stats,
    output_path
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # float64 -> uint8
    image = np.clip(
        np.rint(panorama),
        0,
        255
    ).astype(np.uint8)

    # RGB -> BGR
    bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    if not cv2.imwrite(
        str(output_path), bgr
    ):
        raise IOError("Failed to save panorama")

    stats_path = output_path.with_name(
        output_path.stem + "_stats.json"
    )

    with open(
        stats_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            stats,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\nSaved panorama:", output_path)
    print("Saved statistics:", stats_path)


# Dataset Execution
def run_set(set_number):

    if set_number not in (1, 2):
        raise ValueError("Invalid dataset")

    folder = Path(f"data/set{set_number}")

    output_path = Path(
        f"results/panoramas/set{set_number}.png"
    )

    print(f"\n===== Set {set_number} Panorama =====")

    try:

        images, paths = load_frames(folder)

        # Set 1과 Set 2에 동일한 설정 적용
        panorama, mask, stats = stitch_panorama(
            images,
            detector="sift",
            ratio_threshold=0.75,
            iterations=500,
            threshold=3.0,
            normalize=True,
            refit=True,
            seed=42,
            reference_index=len(images) // 2,
            method="inverse",
            interpolation="bilinear",
            band_width=None
        )
        stats["dataset"] = set_number

        stats["frames"] = [
            p.name for p in paths
        ]

        stats["status"] = "success"

        save_results(
            panorama,
            stats,
            output_path
        )

        return panorama, mask, stats

    except (ValueError, OSError, np.linalg.LinAlgError) as e:

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        failure_path = output_path.with_name(
            output_path.stem + "_stats.json"
        )

        failure = {
            "dataset": set_number,
            "status": "failed",
            "error": str(e)
        }

        with open(
            failure_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                failure,
                f,
                indent=2,
                ensure_ascii=False
            )

        print("Pipeline failed:", e)
        print("Saved failure statistics:", failure_path)

        raise
