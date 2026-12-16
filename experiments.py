import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.panorama import load_frames, extract_features
from src.matching import match_features
from src.homography import estimate_homography, reprojection_errors
from src.sift_detector import detect_sift
from src.sift_descriptor import describe_sift
from src.ransac import ransac_homography
from scripts.test_pairs import downscaled_copy, rotated_copy, correct_matches


def evaluate_matches(features_a, features_b, T, tolerance):
    matches = match_features(features_a['descriptors'], features_b['descriptors'], ratio_threshold=0.75)
    ok = correct_matches(features_a['points'], features_b['points'], matches, T, tol=tolerance)
    total = len(matches)
    correct = int(ok.sum())
    return total, correct, correct / total if total else None


def save_experiment_results(results, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    with (output / 'results.json').open('w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, allow_nan=False)


def print_result(group, condition, total, correct, precision):
    p = f'{precision:.2%}' if precision is not None else 'N/A'
    print(f'{group:15s} | {condition:20s} | Matches: {total:4d} | Correct: {correct:4d} | Precision: {p}', flush=True)


def plot_metric(results, output, group_key, condition_key, metric, ylabel, title, filename,
                percent=False, log=False, adjacent=False, limit_line=None):
    groups = list(dict.fromkeys(r[group_key] for r in results))
    conditions = list(dict.fromkeys(r[condition_key] for r in results))
    labels = [c + '*' if adjacent and c.startswith('Adjacent') else c for c in conditions]
    x = np.arange(len(conditions))
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(13, 6))
    for j, group in enumerate(groups):
        values = []
        for condition in conditions:
            row = next(r for r in results if r[group_key] == group and r[condition_key] == condition)
            value = row[metric]
            values.append(np.nan if value is None else value * (100 if percent else 1))
        offset = (j - (len(groups)-1)/2) * width
        ax.bar(x + offset, values, width, label=str(group))
        for k, value in enumerate(values):
            if not np.isfinite(value):
                ax.text(x[k]+offset, 0.02, 'N/A', transform=ax.get_xaxis_transform(), ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if percent:
        ax.set_ylim(0, 105)
    if log:
        ax.set_yscale('log')
    if limit_line is not None:
        ax.axhline(limit_line, color='red', linestyle='--', label=f'{limit_line} iterations')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    if adjacent:
        fig.text(0.5, 0.01, '* Adjacent-frame scores are estimates using manual checkpoint homographies.', ha='center', fontsize=9)
        fig.tight_layout(rect=[0, 0.04, 1, 1])
    else:
        fig.tight_layout()
    fig.savefig(output / filename, dpi=200)
    plt.close(fig)


def plot_comparison(results, output, group_key, title, adjacent=False):
    plot_metric(results, output, group_key, 'condition', 'correct_matches', 'Correct Matches', f'{title}. Correct Matches', 'correct_matches.png', adjacent=adjacent)
    plot_metric(results, output, group_key, 'condition', 'precision', 'Precision (%)', f'{title}. Matching Precision', 'precision.png', percent=True, adjacent=adjacent)


def load_checkpoints(images):
    with open('data/set1/checkpoints.json', encoding='utf-8') as f:
        raw = json.load(f)
    checkpoints = {}
    for i in range(len(images)-1):
        key = f'{i}-{i+1}'
        points = np.asarray(raw[key], dtype=np.float64)
        if points.shape != (5, 4) or not np.isfinite(points).all():
            raise ValueError(f'Invalid checkpoints: {key}')
        checkpoints[key] = points
    return checkpoints


# E1a — Detector comparison

def run_e1a():
    images, paths = load_frames('data/set1')
    output = Path('results/experiments/E1a')
    checkpoints = load_checkpoints(images)
    reference_transforms = {key: estimate_homography(p[:, :2], p[:, 2:], normalize=True) for key, p in checkpoints.items()}
    gray = cv2.cvtColor(images[0], cv2.COLOR_RGB2GRAY)
    scaled_pairs = {}
    for factor in [1.5, 2.0, 3.0]:
        small, T = downscaled_copy(gray, factor)
        scaled_pairs[factor] = (np.repeat(small[:, :, None], 3, axis=2), T)
    results = []
    for detector in ['harris', 'sift']:
        print(f'\n===== {detector.upper()} =====', flush=True)
        features = [extract_features(image, detector=detector) for image in images]
        pairs = []
        for i in range(len(images)-1):
            key = f'{i}-{i+1}'
            pairs.append((f'Adjacent {key}', features[i], features[i+1], reference_transforms[key], 5.0, 'estimated_manual_H'))
        for factor, (small_rgb, T) in scaled_pairs.items():
            pairs.append((f'Downscale {factor}x', features[0], extract_features(small_rgb, detector=detector), T, 2.0, 'known_transform'))
        for condition, fa, fb, T, tolerance, evaluation in pairs:
            total, correct, precision = evaluate_matches(fa, fb, T, tolerance)
            results.append(dict(detector=detector, condition=condition, matches=total, correct_matches=correct, precision=precision, evaluation=evaluation, tolerance_px=tolerance))
            print_result(detector, condition, total, correct, precision)
    save_experiment_results(results, output)
    plot_comparison(results, output, 'detector', 'E1a', adjacent=True)
    print('E1a completed!')


# E1b — Gaussian weighting and descriptor clipping (Lowe, 2004, Section 6.1)
# https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf
# The lecture baseline is unchanged. Bilinear sampling is OFF in all versions.
# Gaussian weighting: src/sift_descriptor.py, build_descriptor(), sigma=8.
# Clipping: unit descriptor -> cap each component at 0.2 -> L2 renormalize.


def clip_sift_descriptors(descriptors, threshold=0.2):
    """Lowe (2004), Sec. 6.1: clip already L2-normalized rows and renormalize.

    Returns a new array; does not modify the baseline descriptors.
    The threshold applies BEFORE the second normalization.
    """
    descriptors = np.asarray(descriptors, dtype=np.float64)
    if descriptors.ndim != 2 or descriptors.shape[1] != 128:
        raise ValueError('Expected descriptors with shape (N, 128)')
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Clipping threshold must be positive and finite')
    if not np.isfinite(descriptors).all() or np.any(descriptors < 0):
        raise ValueError('Expected finite, nonnegative SIFT descriptors')

    clipped = np.minimum(descriptors, threshold)
    norms = np.linalg.norm(clipped, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError('Unexpected zero-norm SIFT descriptor')
    return clipped / norms


def run_e1b(baseline_only=False):
    images, paths = load_frames('data/set1')
    # Preserve the previous Bilinear/Gaussian experiment results.
    output = Path('results/experiments/E1b/gaussian_clipping')
    if baseline_only:
        output = output / 'baseline'
    gray = cv2.cvtColor(images[0], cv2.COLOR_RGB2GRAY)
    samples = {'Original': gray}
    transforms = {}
    for factor in [1.5, 2.0, 3.0]:
        key = f'Downscale {factor}x'
        samples[key], transforms[key] = downscaled_copy(gray, factor)
    for angle in [15, 30, 90]:
        key = f'Rotation {angle}deg'
        samples[key], transforms[key] = rotated_copy(gray, angle)

    # version, Gaussian weighting, descriptor clipping
    versions = [
        ('V0 Baseline', False, False),
        ('V1 Gaussian', True, False),
        ('V2 Combined', True, True),
        ('V3 Clipping', False, True),
    ]
    if baseline_only:
        versions = versions[:1]

    # Use exactly the same detected keypoints for every descriptor version.
    detected = {}
    for key, image in samples.items():
        image = image.astype(np.float64) / 255.0
        points, scales, scores = detect_sift(image)
        detected[key] = (image, points, scales)
        print(f'{key}: {len(points)} keypoints', flush=True)

    # Clipping is a post-processing step, so reuse the two unclipped variants.
    # This also guarantees identical keypoint indices within each ablation pair.
    feature_cache = {}
    results = []
    summaries = []
    for version, gaussian, clipping in versions:
        print(f'\n===== {version} =====', flush=True)
        if gaussian not in feature_cache:
            base_features = {}
            for key, (image, points, scales) in detected.items():
                descriptors, angles, valid = describe_sift(
                    image, points, scales=scales,
                    bilinear=False, gaussian_weight=gaussian
                )
                base_features[key] = dict(
                    points=points[valid], descriptors=descriptors
                )
            feature_cache[gaussian] = base_features

        features = {}
        for key, feature in feature_cache[gaussian].items():
            descriptors = feature['descriptors']
            if clipping:
                descriptors = clip_sift_descriptors(descriptors, threshold=0.2)
            features[key] = dict(
                points=feature['points'], descriptors=descriptors
            )

        current = []
        for condition, T in transforms.items():
            # Same ratio threshold (0.75) and geometric tolerance (2 px)
            # as the original E1b, for a fair comparison.
            total, correct, precision = evaluate_matches(
                features['Original'], features[condition], T, 2.0
            )
            row = dict(
                version=version, condition=condition,
                bilinear=False, gaussian_weight=gaussian,
                descriptor_clipping=clipping,
                clipping_threshold=0.2 if clipping else None,
                matches=total, correct_matches=correct, precision=precision
            )
            results.append(row)
            current.append(row)
            print_result(version, condition, total, correct, precision)

        total = sum(row['matches'] for row in current)
        correct = sum(row['correct_matches'] for row in current)
        summaries.append(dict(
            version=version, gaussian_weight=gaussian,
            descriptor_clipping=clipping,
            matches=total, correct_matches=correct,
            precision=correct / total if total else None
        ))
        # Save completed versions even if a later version is interrupted.
        save_experiment_results(results, output)
        with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)

    plot_comparison(results, output, 'version', 'E1b. Gaussian and Clipping')
    if not baseline_only:
        # Signed change relative to V2 (both improvements enabled).
        combined = next(row for row in summaries if row['version'] == 'V2 Combined')
        ablations = []
        for removed, name in [('Gaussian Weighting', 'V3 Clipping'),
                              ('Descriptor Clipping', 'V1 Gaussian')]:
            row = next(row for row in summaries if row['version'] == name)
            delta_pp = (
                100 * (row['precision'] - combined['precision'])
                if row['precision'] is not None and combined['precision'] is not None
                else None
            )
            ablations.append(dict(
                removed=removed, compared_version=name,
                delta_matches=row['matches'] - combined['matches'],
                delta_correct_matches=row['correct_matches'] - combined['correct_matches'],
                delta_precision_pp=delta_pp
            ))
        with (output / 'ablation.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(ablations[0].keys()))
            writer.writeheader()
            writer.writerows(ablations)
    print(f'E1b completed! Results: {output}', flush=True)


def extract_set1_features(images):
    features = []
    for i, image in enumerate(images):
        f = extract_features(image, detector='sift')
        features.append(f)
        print(f'Frame {i}: {len(f["points"])} features', flush=True)
    return features


def matched_coordinates(fa, fb, ratio_threshold=0.75):
    matches = match_features(fa['descriptors'], fb['descriptors'], ratio_threshold=ratio_threshold)
    return fa['points'][matches[:, 0]], fb['points'][matches[:, 1]]


# E2 — Ratio test

def run_e2():
    images, paths = load_frames('data/set1')
    output = Path('results/experiments/E2')
    features = extract_set1_features(images)
    results = []
    for label, ratio_threshold in [('Off', None), ('0.6', 0.6), ('0.75', 0.75), ('0.9', 0.9)]:
        print(f'\n===== Ratio {label} =====', flush=True)
        for i in range(len(images)-1):
            src, dst = matched_coordinates(features[i], features[i+1], ratio_threshold)
            pair = f'{i}-{i+1}'
            row = dict(pair=pair, ratio_test=label, ratio_threshold=ratio_threshold, matches=len(src), inliers=None, inlier_ratio=None, required_iterations=None, ransac_iterations=500, ransac_threshold=3.0, confidence=0.99, seed=42+i, status='pending', error='')
            try:
                H, mask, stats = ransac_homography(src, dst, iterations=500, threshold=3.0, normalize=True, refit=True, seed=42+i, confidence=0.99, image_shapes=None)
                n = stats['required_iterations']
                row.update(inliers=int(stats['inlier_count']), inlier_ratio=float(stats['inlier_ratio']), required_iterations=int(n) if np.isfinite(n) else None, status='success')
                print(f'Pair {pair} | Matches: {len(src)} | Inliers: {row["inliers"]} | Ratio: {row["inlier_ratio"]:.2%} | Required Iterations: {row["required_iterations"]}', flush=True)
            except (ValueError, np.linalg.LinAlgError) as error:
                row.update(status='failed', error=str(error))
                print(f'Pair {pair} | FAILED: {error}', flush=True)
            results.append(row)
        save_experiment_results(results, output)
    plot_metric(results, output, 'pair', 'ratio_test', 'matches', 'Number of Matches', 'E2. Number of Matches', 'matches.png')
    plot_metric(results, output, 'pair', 'ratio_test', 'inlier_ratio', 'Inlier Ratio (%)', 'E2. Inlier Ratio', 'inlier_ratio.png', percent=True)
    plot_metric(results, output, 'pair', 'ratio_test', 'required_iterations', 'Required RANSAC Iterations', 'E2. Required RANSAC Iterations', 'required_iterations.png', log=True, limit_line=500)
    print('E2 completed!')


# E3 — Homography: normalization and all-inlier refitting

def run_e3():
    images, paths = load_frames('data/set1')
    output = Path('results/experiments/E3')
    checkpoints = load_checkpoints(images)
    features = extract_set1_features(images)
    versions = [('Normalized / 4-point', True, False), ('Normalized / refit', True, True), ('Raw / 4-point', False, False), ('Raw / refit', False, True)]
    results = []
    for i in range(len(images)-1):
        pair = f'{i}-{i+1}'
        src, dst = matched_coordinates(features[i], features[i+1], 0.75)
        p = checkpoints[pair]
        for label, normalize, refit in versions:
            row = dict(pair=pair, condition=label, normalize=normalize, refit=refit, matches=len(src), inliers=None, sample_inliers=None, refit_success=None, checkpoint_1_px=None, checkpoint_2_px=None, checkpoint_3_px=None, checkpoint_4_px=None, checkpoint_5_px=None, mean_error_px=None, max_error_px=None, iterations=500, threshold_px=3.0, seed=42+i, status='pending', error='')
            try:
                H, mask, stats = ransac_homography(src, dst, iterations=500, threshold=3.0, normalize=normalize, refit=refit, seed=42+i, confidence=0.99, image_shapes=None)
                errors = reprojection_errors(H, p[:, :2], p[:, 2:])
                row.update(inliers=int(stats['inlier_count']), sample_inliers=int(stats['sample_inlier_count']), refit_success=bool(stats['refit_success']))
                for k, error in enumerate(errors, 1):
                    row[f'checkpoint_{k}_px'] = float(error) if np.isfinite(error) else None
                if not np.isfinite(errors).all():
                    raise ValueError('Non-finite checkpoint reprojection error')
                row.update(mean_error_px=float(errors.mean()), max_error_px=float(errors.max()), status='success' if not refit or stats['refit_success'] else 'refit_failed_fallback')
                print(f'Pair {pair} | {label:22s} | Inliers: {row["inliers"]} | Mean: {row["mean_error_px"]:.4f}px | Max: {row["max_error_px"]:.4f}px | {row["status"]}', flush=True)
            except (ValueError, np.linalg.LinAlgError) as error:
                row.update(status='failed', error=str(error))
                print(f'Pair {pair} | {label} | FAILED: {error}', flush=True)
            results.append(row)
        save_experiment_results(results, output)
    plot_metric(results, output, 'condition', 'pair', 'mean_error_px', 'Mean checkpoint error (px)', 'E3. Homography comparison', 'comparison.png')
    print('E3 completed!')


# E4 — RANSAC iterations and reprojection threshold

def run_e4():
    images, paths = load_frames('data/set1')
    output = Path('results/experiments/E4')
    output.mkdir(parents=True, exist_ok=True)
    features = extract_set1_features(images)
    runs, results = [], []
    for i in range(len(images)-1):
        pair = f'{i}-{i+1}'
        src, dst = matched_coordinates(features[i], features[i+1], 0.75)
        for iterations in (20, 100, 500):
            for threshold in (1.0, 3.0, 10.0):
                counts = []
                for trial in range(10):
                    seed = 42 + i + trial * 1000
                    row = dict(pair=pair, iterations=iterations, threshold_px=threshold,
                               trial=trial+1, seed=seed, matches=len(src), inliers=None,
                               inlier_ratio=None, status='failed', error='')
                    try:
                        H, mask, stats = ransac_homography(
                            src, dst, iterations=iterations, threshold=threshold,
                            normalize=True, refit=True, seed=seed,
                            confidence=0.99, image_shapes=None)
                        count = int(stats['inlier_count'])
                        counts.append(count)
                        row.update(inliers=count, inlier_ratio=float(stats['inlier_ratio']), status='success')
                    except (ValueError, np.linalg.LinAlgError) as error:
                        row['error'] = str(error)
                    runs.append(row)
                mean = float(np.mean(counts)) if counts else None
                variance = float(np.var(counts, ddof=0)) if counts else None
                sd = float(np.sqrt(variance)) if variance is not None else None
                results.append(dict(pair=pair, iterations=iterations, threshold_px=threshold,
                                    matches=len(src), trials=10, successful_runs=len(counts),
                                    failed_runs=10-len(counts), mean_inliers=mean,
                                    variance_inliers=variance, std_inliers=sd,
                                    min_inliers=min(counts) if counts else None,
                                    max_inliers=max(counts) if counts else None))
                mean_text = f'{mean:.2f}' if mean is not None else 'N/A'
                var_text = f'{variance:.2f}' if variance is not None else 'N/A'
                print(f'Pair {pair} | Iterations: {iterations:3d} | Tau: {threshold:g}px | '
                      f'Mean inliers: {mean_text} | Variance: {var_text} | Success: {len(counts)}/10', flush=True)
                save_experiment_results(results, output)
                with (output / 'runs.csv').open('w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
                    writer.writeheader()
                    writer.writerows(runs)
                with (output / 'runs.json').open('w', encoding='utf-8') as f:
                    json.dump(runs, f, indent=2, allow_nan=False)
    plot_e4(results, output)
    print('E4 completed!')


def plot_e4(results, output):
    pairs = list(dict.fromkeys(r['pair'] for r in results))
    for metric, ylabel, filename in [
        ('mean_inliers', 'Mean inliers (+/- 1 SD)', 'mean_inliers.png'),
        ('variance_inliers', 'Inlier-count variance (ddof=0)', 'variance.png')
    ]:
        fig, axes = plt.subplots(1, len(pairs), figsize=(6*len(pairs), 5), squeeze=False)
        for ax, pair in zip(axes[0], pairs):
            x = np.arange(3)
            for j, threshold in enumerate((1.0, 3.0, 10.0)):
                rows = [next(r for r in results if r['pair']==pair and r['iterations']==n and r['threshold_px']==threshold) for n in (20, 100, 500)]
                values = np.array([r[metric] if r[metric] is not None else np.nan for r in rows])
                errors = np.array([r['std_inliers'] if r['std_inliers'] is not None else np.nan for r in rows])
                positions = x + (j-1)*0.24
                valid = np.isfinite(values)
                ax.bar(positions[valid], values[valid], 0.24,
                       yerr=errors[valid] if metric=='mean_inliers' else None,
                       capsize=3, label=f'Tau = {threshold:g}px')
                for pos, r in zip(positions, rows):
                    if r['failed_runs']:
                        ax.text(pos, 0.02, f"{r['successful_runs']}/10", transform=ax.get_xaxis_transform(), ha='center', fontsize=8)
            ax.set_xticks(x, ['20', '100', '500'])
            ax.set_xlabel('RANSAC iterations')
            ax.set_ylabel(ylabel)
            ax.set_title(f'Pair {pair}')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
        fig.suptitle('E4. RANSAC comparison (successful runs only)')
        fig.tight_layout()
        fig.savefig(output / filename, dpi=200)
        plt.close(fig)


# E5: same baseline homographies and canvas, change only warping/interpolation.
def run_e5():
    from src.warping import compute_canvas, warp_image

    images, paths = load_frames('data/set1')
    output = Path('results/experiments/E5')
    output.mkdir(parents=True, exist_ok=True)
    stats_path = Path('results/panoramas/set1_stats.json')
    with stats_path.open(encoding='utf-8') as f:
        stats = json.load(f)
    if stats.get('status') != 'success':
        raise ValueError('Run the successful Set 1 baseline panorama first.')
    if stats.get('frames') is not None and stats['frames'] != [Path(p).name for p in paths]:
        raise ValueError('Set 1 frame names differ from the saved panorama statistics.')
    transforms = np.asarray(stats['chained_homographies'], dtype=np.float64)
    if transforms.shape != (len(images), 3, 3):
        raise ValueError('Saved homographies do not match the current frames.')
    canvas_shape, canvas_transforms, _ = compute_canvas(images, transforms)
    variants = [('inverse', 'bilinear'), ('inverse', 'nearest'),
                ('forward', 'nearest'), ('forward', 'bilinear')]
    results = []
    expected_union = np.zeros(canvas_shape, dtype=bool)
    unions = {v: np.zeros(canvas_shape, dtype=bool) for v in variants}
    # Use inverse bilinear support as the fixed reference footprint.
    # A hole is a missing valid pixel inside that footprint, not black intensity.
    for i, (image, H) in enumerate(zip(images, canvas_transforms)):
        warped, expected = warp_image(image, H, canvas_shape,
                                      method='inverse', interpolation='bilinear')
        del warped
        expected = np.asarray(expected, dtype=bool)
        expected_union |= expected
        for method, interpolation in variants:
            if (method, interpolation) == ('inverse', 'bilinear'):
                mask = expected
            else:
                warped, mask = warp_image(image, H, canvas_shape,
                                          method=method, interpolation=interpolation)
                del warped
                mask = np.asarray(mask, dtype=bool)
            unions[(method, interpolation)] |= mask
            row = e5_hole_row(f'Frame {i}', method, interpolation, expected, mask)
            results.append(row)
            print(f"{row['region']} | {method:7s} / {interpolation:8s} | "
                  f"Holes: {row['holes']:8d} / {row['expected_pixels']} | "
                  f"{row['hole_ratio']:.4%}" if row['hole_ratio'] is not None else str(row), flush=True)
        save_experiment_results(results, output)
    # Also report holes in the union of all warped frames, before blending.
    for method, interpolation in variants:
        row = e5_hole_row('Panorama union', method, interpolation,
                          expected_union, unions[(method, interpolation)])
        results.append(row)
        print(f"Panorama union | {method:7s} / {interpolation:8s} | Holes: {row['holes']}", flush=True)
    save_experiment_results(results, output)
    plot_e5(results, output)
    print('E5 completed!')


def e5_hole_row(region, method, interpolation, expected, mask):
    count = int(np.count_nonzero(expected))
    holes = int(np.count_nonzero(expected & ~mask))
    return dict(region=region, method=method, interpolation=interpolation,
                expected_pixels=count, valid_pixels=int(np.count_nonzero(mask)),
                holes=holes, hole_ratio=holes/count if count else None,
                outside_reference_pixels=int(np.count_nonzero(mask & ~expected)))


def plot_e5(results, output):
    variants = [('forward', 'nearest'), ('forward', 'bilinear'),
                ('inverse', 'nearest'), ('inverse', 'bilinear')]
    regions = list(dict.fromkeys(r['region'] for r in results))
    x = np.arange(len(regions))
    fig, ax = plt.subplots(figsize=(10, 5))
    for j, (method, interpolation) in enumerate(variants):
        values = [next(r['holes'] for r in results if r['region'] == region
                       and r['method'] == method and r['interpolation'] == interpolation)
                  for region in regions]
        ax.bar(x + (j-1.5)*0.2, values, 0.2, label=f'{method} / {interpolation}')
    ax.set_xticks(x, regions)
    ax.set_ylabel('Missing pixels inside inverse-warp support')
    ax.set_title('E5. Warping holes (fixed canvas and homographies)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / 'holes.png', dpi=200)
    plt.close(fig)


# E6: compare alpha blending widths on fixed baseline geometry.
def run_e6():
    from src.warping import compute_canvas, warp_image
    from src.blending import alpha_blend

    images, paths = load_frames('data/set1')
    output = Path('results/experiments/E6')
    output.mkdir(parents=True, exist_ok=True)
    with open('results/panoramas/set1_stats.json', encoding='utf-8') as f:
        stats = json.load(f)
    if stats.get('status') != 'success':
        raise ValueError('Run the successful Set 1 baseline first.')
    if stats.get('frames') is not None and stats['frames'] != [Path(p).name for p in paths]:
        raise ValueError('Saved panorama frame names do not match current frames.')
    transforms = np.asarray(stats['chained_homographies'], dtype=np.float64)
    if transforms.shape != (len(images), 3, 3):
        raise ValueError('Saved homographies do not match the current frames.')
    canvas_shape, canvas_transforms, _ = compute_canvas(images, transforms)
    widths = [0, 10, 50, 200, None]
    results = []
    # Reuse fixed geometry. Rewarp per width to limit peak memory.
    preview_paths = []
    for width in widths:
        label = 'full' if width is None else str(width)
        pano, mask = warp_image(images[0], canvas_transforms[0], canvas_shape,
                                method='inverse', interpolation='bilinear')
        overlap_count = mixed_count = seam_samples = 0
        seam_sum = 0.0
        mixed_difference_sum = 0.0
        for i in range(1, len(images)):
            warped, valid = warp_image(images[i], canvas_transforms[i], canvas_shape,
                                       method='inverse', interpolation='bilinear')
            blended, union, alpha = alpha_blend(pano, mask, warped, valid, band_width=width)
            overlap = mask & valid
            # Row-wise measurements avoid allocating several full RGB arrays.
            for y in np.flatnonzero(overlap.any(axis=1)):
                xs = np.flatnonzero(overlap[y])
                overlap_count += len(xs)
                mixed = xs[(alpha[y, xs] > 0) & (alpha[y, xs] < 1)]
                mixed_count += len(mixed)
                if len(mixed):
                    mixed_difference_sum += float(np.abs(pano[y, mixed] - warped[y, mixed]).mean(axis=1).sum())
                # Measure RGB jump across the common overlap center.
                k = (int(xs[0]) + int(xs[-1])) // 2
                if k+1 < canvas_shape[1] and overlap[y, k] and overlap[y, k+1]:
                    seam_sum += float(np.abs(blended[y, k+1] - blended[y, k]).mean())
                    seam_samples += 1
            pano, mask = blended, union
            del blended, union, warped, valid, alpha, overlap
        image_path = output / f'band_{label}.png'
        rgb = np.clip(np.rint(pano), 0, 255).astype(np.uint8)
        if not cv2.imwrite(str(image_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f'Could not save {image_path}')
        del pano, mask, rgb
        row = dict(band_width=label, overlap_pixels=overlap_count,
                   mixed_pixels=mixed_count,
                   mixed_ratio=mixed_count/overlap_count if overlap_count else None,
                   mean_center_jump_rgb=seam_sum/seam_samples if seam_samples else None,
                   seam_samples=seam_samples,
                   mean_mixed_input_difference_rgb=mixed_difference_sum/mixed_count if mixed_count else None,
                   panorama=str(image_path))
        results.append(row)
        preview_paths.append((label, image_path))
        save_experiment_results(results, output)
        print(f'Band {label:>4} | overlap: {overlap_count} | mixed: {mixed_count} | '
              f'center jump: {row["mean_center_jump_rgb"]} | '
              f'mixed input difference: {row["mean_mixed_input_difference_rgb"]}', flush=True)
    # Same framing for each width; full resolution PNGs are saved separately.
    fig, axes = plt.subplots(len(preview_paths), 1, figsize=(13, 13))
    for ax, (label, path) in zip(axes, preview_paths):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f'Could not read {path}')
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(f'Band width: {label}' + (' px' if label != 'full' else ' overlap'))
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=160)
    plt.close(fig)
    # Center jump is a seam-visibility proxy; mixed area and input disagreement
    # characterize potential ghosting, not independently verified ghosting counts.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = [r['band_width'] for r in results]
    axes[0].bar(labels, [r['mean_center_jump_rgb'] if r['mean_center_jump_rgb'] is not None else np.nan for r in results])
    axes[0].set_ylabel('Mean RGB jump (0–255)')
    axes[0].set_title('Overlap center discontinuity (proxy)')
    axes[1].bar(labels, [100*r['mixed_ratio'] if r['mixed_ratio'] is not None else np.nan for r in results])
    axes[1].set_ylabel('Mixed overlap pixels (%)')
    axes[1].set_title('Potential ghosting region')
    for ax in axes:
        ax.set_xlabel('Band width (px or full)')
        ax.grid(axis='y', alpha=.3)
    fig.tight_layout()
    fig.savefig(output / 'metrics.png', dpi=200)
    plt.close(fig)
    print('E6 completed!')


# E7 — Frame interval: same start/end for all intervals.
def run_e7():
    import subprocess
    import sys
    from src.homography import project_points

    output = Path('results/experiments/E7')
    output.mkdir(parents=True, exist_ok=True)
    with Path('data/set1/summary.json').open(encoding='utf-8') as f:
        base = json.load(f)
    video = Path(base['video'])
    if not video.is_file():
        video = Path('data/videos') / video.name
    if not video.is_file():
        raise FileNotFoundError(f'Set 1 source video not found: {base["video"]}')
    frames_dir = Path('data/set1_e7_every5')
    # Run the supplied extraction tool once; every 15/30/60 is an exact subset.
    subprocess.run([sys.executable, 'scripts/extract_frames.py', str(video),
                    '--set', '1', '--every', '5', '--long-side',
                    str(base['long_side']), '--out', str(frames_dir)], check=True)
    with (frames_dir / 'summary.json').open(encoding='utf-8') as f:
        summary = json.load(f)
    saved = {int(r['src_frame']): r['file'] for r in summary['saved']}
    end = (max(saved) // 60) * 60
    if end < 60:
        raise ValueError('At least 61 source frames are needed for an every-60 comparison.')
    ids = list(range(0, end+1, 5))
    if any(i not in saved for i in ids):
        raise ValueError('Extraction is missing a required source frame.')
    features = {}
    last_shape = None
    for i in ids:
        bgr = cv2.imread(str(frames_dir / saved[i]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f'Cannot read source frame {i}')
        last_shape = bgr.shape[:2]
        features[i] = extract_features(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), detector='sift')
        print(f'E7 frame {i}/{end}: {len(features[i]["points"])} features', flush=True)

    def estimate_pair(a, b):
        src, dst = matched_coordinates(features[a], features[b])
        H, mask, stats = ransac_homography(src, dst, iterations=500,
            threshold=3.0, normalize=True, refit=True, seed=42+a, image_shapes=None)
        return H, mask, stats, src, dst

    # Optional manual endpoint points are independent ground-truth annotations.
    # Otherwise use direct first-to-last RANSAC matches as a proxy, not ground truth.
    endpoint_file = Path('data/set1_e7_endpoint_checkpoints.json')
    eval_src = eval_dst = None
    reference_kind = 'unavailable'
    direct_count = None
    direct_error = None
    if endpoint_file.exists():
        with endpoint_file.open(encoding='utf-8') as f:
            annotations = json.load(f)
        points = np.asarray(annotations[f'0-{end}'], dtype=float)
        if points.shape != (5, 4) or not np.isfinite(points).all():
            raise ValueError('Endpoint checkpoints must contain five finite [x,y,xprime,yprime] rows.')
        eval_src, eval_dst = points[:, :2], points[:, 2:]
        reference_kind = 'manual_endpoint_checkpoints'
    else:
        try:
            Hd, mask, stats, src, dst = estimate_pair(0, end)
            direct_count = int(mask.sum())
            # A minimal 4-point fit is insufficient as a meaningful independent reference.
            if direct_count >= 8:
                eval_src, eval_dst = src[mask], dst[mask]
                err = reprojection_errors(Hd, eval_src, eval_dst)
                direct_error = float(err.mean()) if np.isfinite(err).all() else None
                reference_kind = 'direct_RANSAC_inliers_proxy'
        except (ValueError, np.linalg.LinAlgError) as error:
            print(f'Direct endpoint reference unavailable: {error}', flush=True)

    results, pairs, chains = [], [], {}
    h, w = last_shape
    probes = np.array([[0,0], [w-1,0], [w-1,h-1], [0,h-1], [(w-1)/2,(h-1)/2]], dtype=float)
    for interval in (5, 15, 30, 60):
        seq = list(range(0, end+1, interval))
        chain = np.eye(3)
        counts = []
        failures = 0
        for a,b in zip(seq, seq[1:]):
            row = dict(interval=interval, source_a=a, source_b=b, matches=None,
                       inliers=None, inlier_ratio=None, status='failed', error='')
            try:
                H, mask, stats, src, dst = estimate_pair(a,b)
                row.update(matches=len(src), inliers=int(stats['inlier_count']),
                           inlier_ratio=float(stats['inlier_ratio']), status='success')
                counts.append(row['inliers'])
                if failures == 0:
                    chain = H @ chain  # first -> current frame
                    norm = np.linalg.norm(chain)
                    if not np.isfinite(norm) or norm <= 0:
                        raise ValueError('Invalid accumulated homography')
                    chain /= norm
            except (ValueError, np.linalg.LinAlgError) as error:
                failures += 1
                row.update(status='failed', error=str(error))
            pairs.append(row)
            print(f'Every {interval:2d} | {a}-{b} | Inliers: {row["inliers"]} | {row["status"]}', flush=True)
        if failures == 0:
            chains[interval] = chain
        last_error = None
        if failures == 0 and eval_src is not None:
            errors = reprojection_errors(chain, eval_src, eval_dst)
            if np.isfinite(errors).all():
                last_error = float(errors.mean())
        results.append(dict(interval=interval, start_src_frame=0, last_src_frame=end,
            frames=len(seq), pairs=len(seq)-1, failed_pairs=failures,
            mean_inliers=float(np.mean(counts)) if counts else None,
            min_inliers=min(counts) if counts else None,
            endpoint_error_px=last_error, endpoint_reference=reference_kind,
            endpoint_points=len(eval_src) if eval_src is not None else 0,
            direct_reference_inliers=direct_count, direct_reference_error_px=direct_error,
            relative_drift_vs_every5_px=None, source_video=str(video)))
        save_experiment_results(results, output)
        with (output/'pair_results.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
            writer.writeheader(); writer.writerows(pairs)

    # Relative consistency metric even if the endpoints do not overlap.
    # Map last-frame corners and center to frame 0, then compare with every-5.
    if 5 in chains:
        try:
            dense = project_points(np.linalg.inv(chains[5]), probes)
            for row in results:
                H = chains.get(row['interval'])
                if H is None:
                    continue
                projected = project_points(np.linalg.inv(H), probes)
                d = np.linalg.norm(projected-dense, axis=1)
                if np.isfinite(d).all():
                    row['relative_drift_vs_every5_px'] = float(d.mean())
        except np.linalg.LinAlgError:
            pass
    save_experiment_results(results, output)
    with (output/'chains.json').open('w', encoding='utf-8') as f:
        json.dump({str(k): v.tolist() for k,v in chains.items()}, f, indent=2, allow_nan=False)
    for row in results:
        print(f'Every {row["interval"]:2d} | Mean inliers: {row["mean_inliers"]} | '
              f'Endpoint error (px): {row["endpoint_error_px"]} | '
              f'Relative drift (px): {row["relative_drift_vs_every5_px"]} | '
              f'Failed pairs: {row["failed_pairs"]}', flush=True)
    fig, axes = plt.subplots(1,3,figsize=(15,5))
    labels = [str(r['interval']) for r in results]
    for ax, metric, title in zip(axes,
        ['mean_inliers','endpoint_error_px','relative_drift_vs_every5_px'],
        ['Mean inliers (successful pairs)',f'Endpoint error (px)\n{reference_kind}',
         'Relative drift vs every-5 (px)']):
        values = [r[metric] if r[metric] is not None else np.nan for r in results]
        ax.bar(labels, values)
        for j,v in enumerate(values):
            if not np.isfinite(v):
                ax.text(j,.04,'N/A',transform=ax.get_xaxis_transform(),ha='center')
        ax.set_title(title,fontsize=10); ax.set_xlabel('Frame interval'); ax.grid(axis='y',alpha=.3)
    fig.tight_layout(); fig.savefig(output/'comparison.png',dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11,5))
    for interval in (5,15,30,60):
        rows = [r for r in pairs if r['interval']==interval]
        ax.plot([r['source_b'] for r in rows], [r['inliers'] if r['status']=='success' else np.nan for r in rows], '.-',label=f'Every {interval}')
    ax.set_xlabel('Destination source-frame index'); ax.set_ylabel('Inliers per pair')
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(output/'inliers_per_pair.png',dpi=200); plt.close(fig)
    print('E7 completed!')


# E8: reference frame comparison on fixed pairwise homographies.
def run_e8():
    from src.chaining import chain_homographies
    from src.homography import project_points

    images, paths = load_frames('data/set1')
    output = Path('results/experiments/E8')
    output.mkdir(parents=True, exist_ok=True)
    with Path('results/panoramas/set1_stats.json').open(encoding='utf-8') as f:
        stats = json.load(f)
    if stats.get('status') != 'success':
        raise ValueError('Run the successful Set 1 baseline panorama first.')
    if stats.get('frames') is not None and stats['frames'] != [Path(p).name for p in paths]:
        raise ValueError('Saved statistics do not match the current frames.')
    pairwise = np.asarray(stats['pairwise_homographies'], dtype=float)
    if pairwise.shape != (len(images)-1, 3, 3):
        raise ValueError('Saved pairwise homographies do not match the current frames.')

    def corners(image):
        h, w = image.shape[:2]
        return np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype=float)

    def area(p):
        x,y = p.T
        return float(abs(np.dot(x,np.roll(y,-1))-np.dot(y,np.roll(x,-1)))/2)

    results, outlines, frame_rows = [], {}, []
    for label, ref in [('First',0),('Middle',len(images)//2)]:
        transforms = chain_homographies(pairwise, reference_index=ref)
        polys, ratios = [], []
        for i,(image,H) in enumerate(zip(images,transforms)):
            p = corners(image)
            z = np.c_[p,np.ones(4)] @ H[2,:]
            q = project_points(H,p)
            finite = bool(np.isfinite(q).all() and np.isfinite(z).all())
            # A zero or sign change of the projective denominator inside the frame
            # implies an unbounded projection; do not assign it a finite area.
            valid = finite and bool(np.all(z>0) or np.all(z<0))
            ratio = area(q)/area(p) if valid and area(p)>0 else None
            if ratio is not None and not np.isfinite(ratio):
                ratio = None; valid = False
            polys.append(q if valid else None)
            ratios.append(ratio)
            frame_rows.append(dict(reference=label, reference_index=ref, frame=i,
                area_stretch=ratio, status='success' if valid else 'unbounded_or_invalid'))
        # Use the same inclusive floor/ceil corner convention as compute_canvas,
        # but report the theoretical bounding box without allocating huge arrays.
        width = height = pixels = None
        status = 'unbounded_or_invalid'
        if all(p is not None for p in polys):
            all_points = np.concatenate(polys)
            low = np.floor(all_points.min(axis=0))
            high = np.ceil(all_points.max(axis=0))
            width = int(high[0])-int(low[0])+1
            height = int(high[1])-int(low[1])+1
            pixels = width*height
            status = 'success' if pixels <= 20_000_000 else 'exceeds_canvas_limit'
        row = dict(reference=label, reference_index=ref,
            first_frame_area_stretch=ratios[0], last_frame_area_stretch=ratios[-1],
            canvas_width=width, canvas_height=height, canvas_pixels=pixels,
            canvas_limit_pixels=20_000_000, status=status)
        results.append(row)
        outlines[label] = polys
        print(f'{label} reference ({ref}) | First stretch: {ratios[0]} | Last stretch: {ratios[-1]} | Canvas: {width} x {height} | {status}',flush=True)
    save_experiment_results(results,output)
    with (output/'frame_results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(frame_rows[0].keys()))
        writer.writeheader();writer.writerows(frame_rows)

    fig, axes = plt.subplots(1,2,figsize=(12,5))
    x=np.arange(len(results))
    for j,(key,label) in enumerate([('first_frame_area_stretch','First frame'),('last_frame_area_stretch','Last frame')]):
        vals=[r[key] if r[key] is not None else np.nan for r in results]
        axes[0].bar(x+(j-.5)*.35,vals,.35,label=label)
        for i,v in enumerate(vals):
            if not np.isfinite(v): axes[0].text(x[i]+(j-.5)*.35,.03,'N/A',transform=axes[0].get_xaxis_transform(),ha='center')
    axes[0].axhline(1,color='gray',linestyle='--',label='Original area')
    axes[0].set_ylabel('Projected area / original area');axes[0].legend()
    vals=[r['canvas_pixels'] if r['canvas_pixels'] is not None else np.nan for r in results]
    axes[1].bar(x,vals)
    for i,v in enumerate(vals):
        if not np.isfinite(v): axes[1].text(x[i],.03,'Unbounded / N/A',transform=axes[1].get_xaxis_transform(),ha='center')
    axes[1].set_ylabel('Canvas pixels')
    axes[1].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    for ax in axes:
        ax.set_xticks(x,[r['reference'] for r in results]);ax.set_xlabel('Reference frame');ax.grid(axis='y',alpha=.3)
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for ax,row in zip(axes,results):
        for i,p in enumerate(outlines[row['reference']]):
            if p is None: continue
            closed=np.vstack([p,p[0]])
            ax.plot(closed[:,0],closed[:,1],label=f'Frame {i}',linewidth=1.5)
        ax.set_title(f"{row['reference']} reference ({row['status']})")
        ax.set_aspect('equal',adjustable='datalim');ax.invert_yaxis();ax.grid(alpha=.2)
        if ax.lines: ax.legend()
    fig.tight_layout();fig.savefig(output/'projected_frames.png',dpi=200);plt.close(fig)
    print('E8 completed!')


# E9 — Same pipeline on Set 2 (parallax).
def run_e9():
    from src.panorama import stitch_panorama, save_results

    output = Path('results/experiments/E9')
    output.mkdir(parents=True, exist_ok=True)
    base = Path('results/panoramas')
    with (base / 'set1_stats.json').open(encoding='utf-8') as f:
        s1 = json.load(f)
    if s1.get('status') != 'success':
        raise ValueError('Run the successful Set 1 baseline first.')
    images1, paths1 = load_frames('data/set1')
    if s1.get('frames') is not None and s1['frames'] != [Path(p).name for p in paths1]:
        raise ValueError('Set 1 frame names do not match saved statistics.')
    if s1['reference_index'] != len(images1)//2:
        raise ValueError('Expected the saved Set 1 middle-reference baseline.')
    settings = dict(detector=s1['detector'], ratio_threshold=s1['ratio_threshold'],
        iterations=s1['ransac_iterations'], threshold=s1['ransac_threshold'],
        normalize=s1['normalize'], refit=s1['refit'], seed=s1['seed'],
        method=s1['warping_method'], interpolation=s1['interpolation'],
        band_width=s1['band_width'])
    with (output/'settings.json').open('w', encoding='utf-8') as f:
        json.dump(dict(settings, reference_policy='middle',
                       descriptor_version=s1.get('descriptor_version','baseline')),
                  f, indent=2, allow_nan=False)

    # Set 1: reuse the existing baseline. Set 2: same parameters and reference policy.
    images2, paths2 = load_frames('data/set2')
    s2 = dict(status='failed', frames=[Path(p).name for p in paths2], error='')
    dest = output/'set2.png'
    # Avoid showing an old panorama if the current run fails.
    if dest.exists():
        dest.unlink()
    try:
        pano, mask, stats = stitch_panorama(images2, reference_index=len(images2)//2, **settings)
        s2.update(stats, status='success', dataset=2)
        save_results(pano, s2, dest)
        del pano, mask
    except (ValueError, OSError, np.linalg.LinAlgError) as error:
        s2.update(status='failed', error=str(error))
        print(f'Set 2 failed: {error}', flush=True)
    with (output/'set2_stats.json').open('w', encoding='utf-8') as f:
        json.dump(s2, f, indent=2, allow_nan=False)

    rows = []
    summaries = []
    for name, stats, images, paths in [('Set 1',s1,images1,paths1), ('Set 2',s2,images2,paths2)]:
        dataset = name.lower().replace(' ','')
        checkpoint_file = Path('data')/dataset/'checkpoints.json'
        checkpoints = {}
        if checkpoint_file.exists():
            with checkpoint_file.open(encoding='utf-8') as f:
                checkpoints = json.load(f)
        Hs = stats.get('pairwise_homographies', [])
        pairs = stats.get('pairs', [])
        current = []
        for i in range(len(images)-1):
            key = f'{i}-{i+1}'
            ps = pairs[i] if i < len(pairs) else {}
            row = dict(dataset=name, pair=key, frame_a=Path(paths[i]).name,
                frame_b=Path(paths[i+1]).name, matches=ps.get('matches'),
                inliers=ps.get('inlier_count'), inlier_ratio=ps.get('inlier_ratio'),
                mean_inlier_error_px=ps.get('mean_inlier_error'), checkpoint_count=0,
                checkpoint_mean_px=None, checkpoint_max_px=None,
                checkpoint_1_px=None, checkpoint_2_px=None, checkpoint_3_px=None,
                checkpoint_4_px=None, checkpoint_5_px=None,
                checkpoint_status='unavailable', pipeline_status=stats.get('status'))
            if key in checkpoints and i < len(Hs):
                p = np.asarray(checkpoints[key], dtype=float)
                if p.shape == (5,4) and np.isfinite(p).all():
                    e = reprojection_errors(np.asarray(Hs[i],dtype=float), p[:,:2], p[:,2:])
                    row['checkpoint_count'] = 5
                    for k, value in enumerate(e, 1):
                        row[f'checkpoint_{k}_px'] = float(value) if np.isfinite(value) else None
                    if np.isfinite(e).all():
                        row.update(checkpoint_mean_px=float(e.mean()), checkpoint_max_px=float(e.max()), checkpoint_status='success')
                    else:
                        row['checkpoint_status'] = 'nonfinite_projection'
                else:
                    row['checkpoint_status'] = 'invalid_checkpoints'
            current.append(row)
            rows.append(row)
            print(f'{name} | Pair {key} | Matches: {row["matches"]} | Inliers: {row["inliers"]} | Inlier ratio: {row["inlier_ratio"]} | Checkpoint mean: {row["checkpoint_mean_px"]} px | {row["checkpoint_status"]}', flush=True)
        valid = [r for r in current if r['matches'] is not None and r['inliers'] is not None]
        nmatch = sum(r['matches'] for r in valid) if valid else None
        ninlier = sum(r['inliers'] for r in valid) if valid else None
        errors = [r['checkpoint_mean_px'] for r in current if r['checkpoint_mean_px'] is not None]
        summaries.append(dict(dataset=name, frames=len(images), evaluated_pairs=len(valid),
            matches=nmatch, inliers=ninlier, pooled_inlier_ratio=ninlier/nmatch if nmatch else None,
            checkpoint_pairs=len(errors), mean_checkpoint_error_px=float(np.mean(errors)) if errors else None,
            canvas_width=stats.get('canvas_width'), canvas_height=stats.get('canvas_height'),
            pipeline_status=stats.get('status'), error=stats.get('error','')))
    save_experiment_results(rows, output)
    with (output/'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader(); writer.writerows(summaries)
    fig, axes = plt.subplots(2,1,figsize=(12,8))
    for ax, name, path, stats in zip(axes, ['Set 1','Set 2'], [base/'set1.png',dest], [s1,s2]):
        image = cv2.imread(str(path)) if path.exists() and stats.get('status') == 'success' else None
        if image is not None:
            ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        else:
            ax.text(.5,.5,stats.get('error') or 'Panorama unavailable',transform=ax.transAxes,ha='center',va='center',wrap=True)
        ax.set_title(f'{name}: {stats.get("status")} (same pipeline)'); ax.axis('off')
    fig.tight_layout(); fig.savefig(output/'comparison.png',dpi=200); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,5))
    for ax, metric, title, scale in [(axes[0],'pooled_inlier_ratio','Pooled inlier ratio (%)',100),
                                    (axes[1],'mean_checkpoint_error_px','Mean manual checkpoint error (px)',1)]:
        vals = [r[metric]*scale if r[metric] is not None else np.nan for r in summaries]
        ax.bar([r['dataset'] for r in summaries],vals)
        for i,v in enumerate(vals):
            if not np.isfinite(v): ax.text(i,.04,'N/A',transform=ax.get_xaxis_transform(),ha='center')
        ax.set_title(title); ax.grid(axis='y',alpha=.3)
        if scale==100: ax.set_ylim(0,105)
    fig.tight_layout(); fig.savefig(output/'metrics.png',dpi=200); plt.close(fig)
    print('E9 completed!', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Panorama Experiments')
    group = parser.add_mutually_exclusive_group()
    for flag in ['e1a', 'e1b-baseline', 'e1b', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7', 'e8', 'e9']:
        group.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    if args.e1a:
        run_e1a()
    elif args.e1b_baseline:
        run_e1b(baseline_only=True)
    elif args.e1b:
        run_e1b()
    elif args.e2:
        run_e2()
    elif args.e3:
        run_e3()
    elif args.e4:
        run_e4()
    elif args.e5:
        run_e5()
    elif args.e6:
        run_e6()
    elif args.e7:
        run_e7()
    elif args.e8:
        run_e8()
    elif args.e9:
        run_e9()
    else:
        parser.print_help()
