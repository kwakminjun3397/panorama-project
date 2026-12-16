# Computer Vision Term Project — Development Log

- 프로젝트명: Homography 기반 이미지 파노라마 구현 및 단계별 성능 비교 분석
- 개발 기간: 2026-12-14 ~ 2026-12-16
- 개발 목적: 직접 촬영한 영상으로 NumPy 기반 Panorama Pipeline을 구현하고, 단계별 알고리즘 및 파라미터의 성능과 한계를 비교·분석함.

## 1. 2026-12-14 — 개발 환경 구성

| 항목                | 구성                    |
|---------------------|-------------------------|
| 운영체제 및 장비    | macOS / MacBook Air     |
| 개발 도구           | Visual Studio Code      |
| 언어 및 가상환경    | Python / venv (`.venv`) |
| 핵심 연산           | NumPy                   |
| 입출력 및 색상 변환 | OpenCV                  |
| 시각화              | Matplotlib              |
| 촬영 장비           | Samsung Galaxy S25+     |

- 프로젝트 폴더를 구성하고 필요한 라이브러리를 설치함.
- 제공된 `extract_frames.py`, `test_pairs.py`를 `scripts/`에 배치함.
- 핵심 알고리즘을 기능별 함수로 분리하여 NumPy 기반으로 구현함. OpenCV의 완성된 특징점 검출, Homography 추정 등은 독립적인 교차 검증에만 사용함.
- 실험별 파라미터와 결과를 저장하여 재현 가능한 구조를 구성함.

## 2. 2026-12-14 — 영상 촬영 및 후보 데이터 선정

Set 1은 삼각대를 활용한 제자리 회전, Set 2는 카메라의 측면 이동을 포함한 촬영으로 구성함. 각 조건에서 3회씩 총 6개 영상을 촬영함. 최종 보고서에는 Galaxy S25+, FHD 1920×1080, 약 30fps, 가로 촬영, 1× 렌즈 및 손떨림 보정 비활성화로 기록함. 초점·노출 고정 여부 및 Set 2 이동 거리와 가까운 물체까지의 거리는 확인 자료가 부족함.

### 2.1 Set 1 후보 비교

| 항목                  | Take 1 | Take 2 | Take 3 |
|-----------------------|-------:|-------:|-------:|
| 영상 길이(초)         |   14.4 |   15.3 |   13.4 |
| 원본 프레임 수        |    433 |    459 |    401 |
| 추정 회전각(°)        |     99 |     73 |    110 |
| 회전 속도 중앙값(°/s) |    6.5 |    4.4 |    7.9 |
| 회전 속도 P90(°/s)    |   12.1 |    9.2 |   13.6 |
| 선명도 중앙값         |   2596 |   2533 |   2504 |
| 선명한 프레임 비율    |   100% |   100% |   100% |
| 추출 프레임 수        |      5 |      4 |      5 |
| 경고 수               |      2 |      0 |      2 |

- Take 1, 3은 과도한 회전각 및 P90 회전 속도로 인해 경고가 발생함.
- 초기 분석에서 후보 영상의 통계가 동일하게 출력되는 문제가 발생하여 입력 파일과 출력 폴더를 분리하고 재분석함. 최초 중복 결과의 정확한 원인은 확정하지 못함.
- 선명도보다 회전 조건을 우선하여 Take 2를 `set1.mp4`로 선정함. 이후 투영 오류로 최종 입력 구간을 다시 조정함.

### 2.2 Set 2 후보 비교

| 항목             | Take 1 | Take 2 | Take 3 |
|------------------|-------:|-------:|-------:|
| 영상 길이(초)    |   14.6 |   13.7 |   11.0 |
| 원본 프레임 수   |    438 |    409 |    331 |
| 선명도 중앙값    |   2044 |   2115 |   2033 |
| 선명한 프레임 수 |    438 |    408 |    331 |
| 추출 프레임 수   |      2 |      2 |      2 |
| 경고 수          |      0 |      0 |      0 |

모든 후보가 스크립트 검사를 통과하였으며, 선명도 중앙값이 가장 높은 Take 2를 `set2.mp4`로 선정함. 두 데이터셋의 목표 Overlap은 0.6, 추출 해상도는 1280×720으로 설정함. 원본 후보 영상 및 실패 기록은 개발 근거로 보존하도록 함.

회전각 및 속도는 영상 기반 추정값이며 P90 통과가 모든 순간의 속도 조건 충족을 의미하지 않음. 선명도는 상대적 Laplacian 분산 기준이며 목표 Overlap은 실제 기하학적 중첩률과 다를 수 있음. Set 2의 이동 거리 및 물체 깊이는 제공 스크립트에서 자동 검증하지 않음.

## 3. 2026-12-15 — 기초 영상 처리 및 특징점 검출

### 3.1 기초 영상 처리 (`src/filters.py`)

| 구현 함수                | 주요 내용                                             |
|--------------------------|-------------------------------------------------------|
| `gaussian_kernel()`      | 2차원 Gaussian 가중치 생성 및 합 1로 정규화           |
| `convolve2d()`           | Edge Padding, 커널 회전 여부 선택, 배열 슬라이싱 연산 |
| `gaussian_blur()`        | Gaussian Kernel과 Convolution 결합                    |
| `image_gradient()`       | Sobel X/Y, Cross-correlation, 1/8 스케일              |
| `gradient_magnitude()`   | 두 Gradient 성분의 제곱합 제곱근                      |
| `gradient_orientation()` | `arctan2()` 및 \[0, 360) 방향 정규화                  |

이미지를 Grayscale 및 float64의 0~1 범위로 변환함. 픽셀별 Python 반복 대신 커널 위치별 배열 연산을 적용함. 개별 검증은 터미널 및 단위 테스트로 수행하고 `main.py`에는 통합 실행 기능을 중심으로 구성함.

| 검토 사항                            | 대응                                              |
|--------------------------------------|---------------------------------------------------|
| Padding 미적용 시 이미지 크기 감소   | Edge Padding으로 좌표계 유지                      |
| Sobel 커널 회전에 따른 부호 반전     | `flip=False` 적용                                 |
| 방향 계산 시 사분면 및 0 나눗셈 문제 | `arctan2()` 적용                                  |
| 정수가 아닌 Gaussian 커널 크기       | 입력 검증 강화 필요성 확인; 실제 반영 여부 미확인 |

### 3.2 Harris Detector (`src/harris.py`)

Structure Tensor → Harris Response → Relative Threshold → Greedy NMS 순서로 구현함. `R = det(M) - k × trace(M)^2`를 이용하고 고유값을 직접 계산하지 않음.

| 파라미터                | 초기 설정 |
|-------------------------|----------:|
| Harris k                |      0.04 |
| Gaussian Kernel / Sigma | 7×7 / 1.0 |
| Relative Threshold      |      0.01 |
| NMS 반경                |       3px |
| 최대 특징점             |      1000 |

응답값 기준 안정 정렬과 NMS로 중복 후보를 제거하고, 특징점 좌표를 (x, y) 순서로 반환함. 특징점이 없더라도 (0, 2) 형태를 유지함.

별도 AI 환경의 인공 이미지 검증에서 Flat/Edge/Corner 응답은 각각 0, -0.001027, 0.005246으로 나타났으며, 41×41 사각형의 네 모서리를 검출함. NMS 예제에서는 후보 4개 중 2개를 유지함. 실제 촬영 이미지에서의 개별 후보 수 및 감소율은 원본 일지에 확정값이 없음.

### 3.3 SIFT Detector (`src/sift_detector.py`)

| 파라미터                | 초기 설정 |
|-------------------------|----------:|
| Octave 수               |         2 |
| Octave당 Scale 구간     |         3 |
| 초기 Sigma / 입력 Sigma | 1.6 / 0.5 |
| Contrast Threshold      |      0.01 |
| 최대 특징점             |      1000 |

- Octave마다 Gaussian 이미지 6개와 DoG 이미지 5개를 생성함.
- 목표 분산과 이전 분산의 차이를 이용하여 추가 Gaussian Blur를 계산함. G3에서 Downsampling하여 다음 Octave를 구성함.
- 공간 및 Scale 방향의 26개 이웃과 비교하여 엄격한 극값을 검출하고 낮은 대비를 제거함.
- 좌표와 대표 Sigma를 원본 좌표계로 환산함. 연속적인 Scale 보정 및 Subpixel 보정은 기본 구현에서 제외함.

별도 환경의 합성 Gaussian Blob 검증에서 입력 Sigma 2.8 및 5.6에 대해 대표 Scale 2.539842 및 5.079683을 검출함. 일정한 밝기 이미지의 DoG 최대 절댓값은 약 3.33×10⁻¹⁶으로 기록됨. 이는 제한된 합성 데이터 검증이며 실제 이미지의 성능은 E1a에서 평가함.

### 3.4 단위 테스트 구성

| 테스트 파일                   | 구성 수 | 확인 상태                                                    |
|-------------------------------|--------:|--------------------------------------------------------------|
| `tests/test_filters.py`       |       9 | 테스트 작성 기록; 실제 장비 통과 수 미확인                   |
| `tests/test_harris.py`        |      10 | AI 환경 재현 테스트 10/10 통과; 실제 장비 미확인             |
| `tests/test_sift_detector.py` |      10 | 테스트 작성 및 합성 예제 검증 기록; 실제 장비 통과 수 미확인 |

전체 29개 테스트를 구성함. `python -m unittest discover -s tests -v`로 실행하도록 계획하였으며, 최종 저장소의 테스트 파일 존재 여부 및 전체 통과 여부는 별도 확인이 필요함.

## 4. 2026-12-15 — SIFT Descriptor 및 Feature Matching

### 4.1 SIFT Descriptor 구현 및 강의 기반 수정

초기 구현은 Detector가 반환한 Scale을 Descriptor에 반영하지 않고 원본 해상도의 고정 Window를 사용함. Lecture 6(86~91p)과 비교하여 강의 기반 Baseline에 적합하지 않음을 확인함. 해당 수정은 새로운 개선 기법이 아닌 기존 구현 오류의 수정으로 분류함.

| 항목          | 초기 구현          | 수정 구현                             |
|---------------|--------------------|---------------------------------------|
| Gradient 계산 | 원본 이미지        | 선택 Scale의 Gaussian 이미지          |
| 대표 방향     | 반경 8px 원형 영역 | 16×16 Window, 36-bin Histogram        |
| Descriptor    | 고정 Window        | Scale-dependent 회전 Window           |
| 최종 표현     | —                  | 4×4 Cell × 8-bin = 128차원, L2 정규화 |

`src/sift_descriptor.py`를 수정하고 `src/panorama.py`에서 검출 Scale을 전달하도록 구성함. Harris에는 고정 Scale, SIFT에는 검출 Scale을 적용함. 초기 구현의 결과는 정식 Baseline으로 사용하지 않음. 이 오류가 이전 Panorama 실패의 직접 원인인지는 확정하지 않음.

### 4.2 Feature Matching (`src/matching.py`)

`compute_distance_matrix()`, `find_nearest_neighbors()`, `lowe_ratio_test()`, `match_features()`를 구성함. Euclidean Distance를 이용하여 첫 번째와 두 번째 최근접 이웃을 찾고 기본 Ratio Threshold 0.75를 적용함.

두 번째 거리가 0인 경우 곱셈 기반 조건으로 처리하고, 후보 Descriptor가 1개뿐이면 Ratio Test에서 제외함. 빈 매칭 배열의 형태를 유지하고 Descriptor의 `valid_indices`를 좌표에 반영함. 전체 3차원 차분 배열 대신 Descriptor별 거리 계산으로 메모리 사용을 줄이도록 구성함.

## 5. 2026-12-15 — Homography 추정 및 Chaining

### 5.1 DLT 및 Coordinate Normalization (`src/homography.py`)

- `normalize_points()`, `build_dlt_matrix()`, `estimate_homography()`, `project_points()`, `reprojection_errors()`를 구현함.
- 대응점 중심을 원점으로 이동하고 평균 거리가 √2가 되도록 정규화함. 2N×9 행렬의 SVD로 Homography를 추정하고 원래 좌표계로 복원함.
- 4-point DLT의 8×9 행렬에서 필요한 영공간을 얻도록 Full SVD를 적용함. 퇴화된 대응점, Rank 부족, 비유한 행렬 및 분모가 0에 가까운 투영을 검사함.

합성 데이터의 최대 재투영 오차는 4점 기준 Raw 1.14×10⁻¹¹px, Normalized 6.03×10⁻¹⁴px로 기록됨. 실제 이미지에서의 개선 효과는 E3에서 별도로 평가함.

### 5.2 RANSAC (`src/ransac.py`)

4개 대응점을 무작위 추출하고 DLT로 후보 모델을 생성함. Reprojection Error로 Inlier를 판단하며, Inlier 수가 동일하면 평균 Inlier Error가 작은 모델을 선택함. 전체 Inlier를 이용한 Refitting 및 최종 Inlier 재계산을 수행함. Refitting 실패 시 기존 모델을 유지하도록 구성함.

기본값은 500회, Threshold 3px, Seed 42, 정규화 및 Refitting 활성화로 설정함. 신뢰도 99%는 이론적 필요 반복 횟수 계산에 사용함. 합성 100개 대응점 검증에서 Inlier 75개를 확보하였으며 평균 Inlier Error는 0.6175px에서 Refitting 후 0.5036px로 감소함.

### 5.3 Homography Chaining

인접 이미지 간 Homography N−1개를 공통 Reference 좌표계에 대한 N개 변환으로 구성함. 기준 이미지에는 Identity Matrix를 사용하고, 좌우 방향에 따라 행렬곱과 역행렬을 적용함. 변환 방향, 곱셈 순서 및 Rank를 검사함. 초기에는 첫 Frame을 기준으로 사용하였으나 이후 Middle Frame으로 변경함.

## 6. 2026-12-15 — Warping 및 Alpha Blending

### 6.1 Image Warping (`src/warping.py`)

`compute_canvas()`, `bilinear_sample()`, `inverse_warp()`, `forward_warp()`, `warp_image()`, `count_holes()`를 구현함. 이미지 네 모서리를 투영하여 Canvas를 계산하고 Translation Matrix로 음수 좌표를 이동함.

Forward 방식은 Nearest Neighbor 또는 Bilinear Splatting을, Inverse 방식은 출력 좌표의 역변환과 보간을 사용함. 충돌 픽셀은 가중 평균하고 유효 영역을 Boolean Mask로 관리함. Inverse Bilinear의 유효 영역을 Hole 측정 기준으로 사용함.

| 문제                         | 대응                     |
|------------------------------|--------------------------|
| 검은색 픽셀과 빈 영역 혼동   | Boolean Mask             |
| 과도한 Canvas 할당           | 최대 20,000,000픽셀 제한 |
| 무한대 투영                  | Projective Horizon 검사  |
| 전체 좌표 배열의 메모리 사용 | 행 단위 Inverse Warping  |
| 비정수 좌표 및 경계 초과     | 보간 및 유효 좌표 검사   |

합성 예제에서 Forward Nearest/Bilinear의 Hole은 각각 33개, Inverse 두 방식은 0개로 기록됨. 실제 영상 결과는 E5에서 측정함.

### 6.2 Alpha Blending

Mask로 단일 유효 영역과 중첩 영역을 구분하고, 중첩 영역에 수평 방향 Linear Alpha Map을 적용함. Band Width 0, 10, 50, 200px 및 Full을 지원하도록 구성함. Band 0은 Hard Seam으로 처리하고 단일 이미지의 유효 영역은 원본 픽셀을 유지함. 행 단위 연산으로 메모리 사용을 줄이도록 구성함. 기본값은 Full Blending임.

## 7. 2026-12-15 — 전체 Pipeline 통합 및 실패 원인 분석

### 7.1 주요 오류 및 변경 이력

| 발생 증상                            | 원인 검토 및 수정                                              | 결과                                |
|--------------------------------------|----------------------------------------------------------------|-------------------------------------|
| `Invalid pairwise homography`        | 역정규화 이후 최종 H의 Rank 및 유한성 검사 추가                | 다음 Chaining 단계 통과             |
| `Image crosses projective horizon`   | 첫 Frame 기준에서 중간 Frame 기준으로 변경, 분모 출력 추가     | 기존 4장 데이터에서는 오류 지속     |
| `Frame 0 crosses projective horizon` | 모서리 분모 부호 혼재 및 Condition Number 약 7.73×10¹⁰ 확인    | RANSAC 기하학적 후보 검사 추가      |
| 생성 성공 후 Ghosting 및 왜곡        | 중첩률 60%→80% 증가 등 검토                                    | 근본적인 정합 문제 해결 여부 미확정 |
| 강의 기반 Baseline과의 차이          | 경험적 RANSAC 기하학적 후보 검사 비활성화(`image_shapes=None`) | 강의 기반 모델 선택 유지            |

중간 기준에서도 Frame 0의 분모가 \[1.0, -0.20066525, -0.60719749, 0.59346776\]으로 나타나 유한한 투영이 불가능함을 확인함. 초기 기하학적 필터를 추가한 후 Panorama 생성에는 성공하였으나 건물의 중복 윤곽과 투영 변형이 관찰됨. 해당 필터의 경험적 기준이 RANSAC 후보 선택에 영향을 줄 수 있으므로 최종 Baseline에서는 비활성화함. 최종 Rank/유한성 검사, Canvas 단계의 Horizon 검사 및 픽셀 제한은 유지함.

### 7.2 초기 4장 데이터의 독립 Check Point 검증

| 이미지 쌍 | RANSAC 평균 오차(px) | Check Point 평균 오차(px) | 최대 오차(px) |
|-----------|---------------------:|--------------------------:|--------------:|
| 0–1       |               0.9645 |                    4.1995 |        6.8983 |
| 1–2       |               1.1852 |                    5.2765 |        6.7075 |
| 2–3       |               1.4379 |                    4.4931 |        9.2349 |

15개 수작업 대응점의 전체 평균 오차는 4.6563px로 기록됨. RANSAC 내부 오차만으로 독립적인 정합 정확도를 판단하기 어렵다는 점을 확인함. 이 값은 초기 4장 데이터의 개발 검증값이며 최종 E3/E9 결과와 혼용하지 않음.

### 7.3 독립 교차 검증

별도 Python 환경에서 실제 Homography/RANSAC 구현을 검증한 기록에 따르면 합성 대응점 80개 중 정상 대응점 60개를 확보하였고 정답 좌표에 대한 평균 오차는 약 0.066px임.

기존 4장의 실제 입력 이미지에서 직접 구현과 OpenCV SIFT/Homography를 교차 검증한 결과, 모든 기준 Frame(0~3)에서 Projective Horizon 오류가 발생함. 전체 회전각 추정값은 직접 구현 90.2°, OpenCV 89.3°였음. 이는 카메라 모델에 기반한 근사값으로 영상 추출 스크립트의 73° 추정값과 측정 방식이 다름.

기준 Frame 자동 선택, 해상도 축소 등도 검토하였으나 근본 원인 해결이 확인되지 않음. 촬영 범위와 평면 투영의 기하학적 한계를 함께 고려하여 입력 영상 구간을 조정하기로 결정함. OpenCV 완성 알고리즘은 검증용으로만 사용함.

## 8. 2026-12-16 — 최종 입력 데이터 확정 및 Baseline 생성

기존 `set1.mp4`의 일부 연속 구간을 추출하여 `set1_trimmed.mp4`를 생성하고 제공 스크립트로 프레임을 다시 추출함. 핵심 강의 기반 알고리즘을 유지한 상태에서 기존 Horizon 및 Canvas 초과 오류 없이 Baseline을 생성함.

| 항목               | 초기 Set 1 |         최종 Set 1 | 최종 Set 2 |
|--------------------|-----------:|-------------------:|-----------:|
| 영상               | `set1.mp4` | `set1_trimmed.mp4` | `set2.mp4` |
| 길이(초)           |       15.3 |               11.2 |    약 13.7 |
| 원본 프레임 수     |        459 |                336 |        409 |
| 추출 프레임 수     |          4 |                  3 |          2 |
| 추정 회전각        |     약 73° |             약 60° |  해당 없음 |
| 회전 속도 중앙값   |     4.4°/s |            4.74°/s |  해당 없음 |
| 선명한 프레임 수   |        459 |                336 |        408 |
| 추출 해상도        |   1280×720 |           1280×720 |   1280×720 |
| 최종 수작업 대응점 |  해당 없음 |               10쌍 |        5쌍 |

최종 입력은 목표 Overlap 0.6을 유지함. 원본 및 조정 영상은 모두 보존하도록 함. 최종 Set 1은 경고 없이 추출되었으나 일부 순간의 추정 회전 속도는 10°/s를 초과함.

Set 2에도 동일한 Pipeline을 적용하여 이미지 생성에는 성공하였으나 건물, 창문 및 난간에서 심각한 왜곡과 Ghosting을 관찰함. 실험 목적에 따라 결과를 인위적으로 보정하지 않음.

최종 입력의 인접 이미지 쌍마다 5개씩 수작업 Check Point를 다시 지정하고 JSON으로 저장함. 초기 4장 데이터의 Check Point와 구분함. 실제 좌표는 사용자가 직접 선택하며 수작업 위치 오차가 포함될 수 있음.

## 9. 2026-12-15~16 — 비교 실험 준비 및 E1a

Lecture 3(보간), Lecture 4(Filter), Lecture 6(특징점), Lecture 7(Panorama)을 검토하고 `logs/predictions.md`에 실험 전 가설을 작성함. 기존 개발 과정의 관찰값과 정식 비교 실험의 예측을 구분함. 최종 실험은 `experiments.py`에서 실험별 함수 및 명령행 옵션으로 실행하도록 구성함.

### E1a — Harris / SIFT Detector (`--e1a`)

동일한 강의 기반 Descriptor 및 Ratio 0.75를 사용하고, 인접 영상은 수작업 Check Point 기반 Homography(허용 오차 5px), 축소 영상은 제공 `test_pairs.py`의 정확한 변환(2px)으로 평가함.

| 조건           | Harris Correct Matches | SIFT Correct Matches |
|----------------|-----------------------:|---------------------:|
| Adjacent 0–1   |                      8 |                    2 |
| Adjacent 1–2   |                    107 |                   61 |
| Downscale 1.5× |                     33 |                  138 |
| Downscale 2×   |                      6 |                   87 |
| Downscale 3×   |                      1 |                   16 |

축소 조건에서 SIFT가 일관되게 우수하였으나 인접 이미지에서는 Harris가 더 많은 Correct Matches를 확보함. 인접 평가가 근사 Homography에 의존함을 고려하고 크기 변화에 대한 강인성을 근거로 SIFT를 유지함.

## 10. 2026-12-16 — E1b Descriptor 개선 및 오류 수정

### 10.1 초기 개선 실험: Bilinear / Gaussian

Lecture 3의 Bilinear Interpolation과 Lecture 4의 Gaussian 개념을 응용함. Gradient의 x/y 성분을 보간하여 방향 순환 문제를 피하고, Gaussian Weighting은 Lowe(2004) §6.1을 참고하여 Sigma 8로 설정함.

초기 실행에서 모든 개선 버전의 Matches, Correct Matches 및 Precision이 동일하게 나타남. Descriptor 벡터 비교에서도 `allclose=True`, 평균 및 최대 차이 0.0을 확인함.

| 발견한 오류                                 | 수정                                          |
|---------------------------------------------|-----------------------------------------------|
| 선택한 Sampling 함수 미호출                 | `sample_window()` 호출로 변경                 |
| Gaussian Weighting 함수 미호출              | `build_descriptor()` 호출 연결                |
| `build_descriptor()` 자기 재귀 및 반환 누락 | Histogram 및 L2 정규화 함수 호출, 반환문 복구 |
| Sampling별 경계 검사 불일치                 | 좌표 계산 및 경계 조건 통일                   |

AI 환경에서 문법 검사 및 테스트 특징점 3개로 Baseline 동일성, 옵션 적용 여부, Descriptor 차원 및 정규화를 검사함. 실제 촬영 데이터 재실험 결과는 다음과 같음.

| 초기 버전   | Matches | Correct Matches | Precision |
|-------------|--------:|----------------:|----------:|
| V0 Baseline |    1703 |            1330 |    78.10% |
| V1 Bilinear |    1860 |            1390 |    74.73% |
| V2 Combined |    1833 |            1375 |    75.01% |
| V3 Gaussian |    1693 |            1312 |    77.50% |

Bilinear 적용 시 Correct Matches는 60개 증가하였으나 Precision은 감소함. 초기 개선 후보로 검토하였으나 최종 E1b의 개선 조합은 이후 변경함. 위 표는 시행착오 기록이며 최종 보고서의 E1b 표와 혼용하지 않음.

### 10.2 최종 개선 실험: Gaussian / Descriptor Clipping (`--e1b`)

최종 보고서와 일치하도록 Lowe(2004) §6.1의 Gaussian Weighting 및 Descriptor Clipping을 비교하는 구성으로 변경함. Gaussian은 Sigma 8, Clipping은 L2 정규화된 Descriptor 원소를 최대 0.2로 제한한 후 재정규화함. 모든 최종 비교 조건에서 Bilinear 옵션은 비활성화함.

`experiments.py`에 `clip_sift_descriptors()`를 추가하고 기존 Descriptor 함수 및 다른 실험을 유지하도록 구성함. 축소 1.5/2/3배 및 회전 15/30/90° 조건에서 Ratio 0.75, 허용 오차 2px로 비교함.

| 최종 버전   | Matches | Correct Matches | Precision |
|-------------|--------:|----------------:|----------:|
| V0 Baseline |    1703 |            1330 |    78.10% |
| V1 Gaussian |    1693 |            1312 |    77.50% |
| V2 Combined |    1669 |            1305 |    78.19% |
| V3 Clipping |    1696 |            1320 |    77.83% |

V2는 Baseline 대비 Precision이 약 0.09%p 증가하였으나 Correct Matches는 25개 감소함. V2에서 Gaussian을 제거하면 15개, Clipping을 제거하면 7개 증가함. 일관된 성능 향상이 확인되지 않아 최종 Pipeline은 Baseline을 유지함. 밝기 변화에 대한 강인성은 별도로 측정하지 않음.

최종 E1b 수치는 별도 제공 `summary.csv` 및 `results.csv`와 대조함. 최종 코드와 결과를 기존 프로젝트에 반영했는지는 제출 전에 확인해야 함. 초기 Bilinear 결과를 삭제하거나 최종 실험 결과로 대체하지 않고 개발 이력으로 구분함.

## 11. 2026-12-16 — E2~E9 비교 실험 및 최종 설정 선정

### E2 — Lowe's Ratio Test (`--e2`)

`run_e2()` 및 `plot_e2()`를 추가하고 동일한 Feature Extraction 결과를 재사용함. RANSAC 500회, 3px, 신뢰도 99% 및 정규화/Refitting을 유지함.

| Ratio | Matches (0–1 / 1–2) | Inlier Ratio (%) | 필요 반복 횟수   |
|-------|---------------------|------------------|------------------|
| Off   | 978 / 935           | 5.42 / 3.10      | 533945 / 4976225 |
| 0.6   | 89 / 68             | 84.27 / 86.76    | 7 / 6            |
| 0.75  | 203 / 127           | 53.20 / 63.78    | 56 / 26          |
| 0.9   | 454 / 282           | 25.11 / 37.59    | 1157 / 229       |

0.6은 Inlier Ratio가 가장 높으나 0.75는 더 많은 Inlier를 확보함. 0.9에서는 일부 쌍의 이론적 필요 반복 횟수가 500회를 초과함. Inlier 수와 비율의 균형을 고려하여 0.75를 유지함. 이론적 반복 횟수는 실제 성공을 보장하지 않음.

### E3 — Normalization 및 All-inlier Refitting (`--e3`)

`run_e3()`에서 정규화 On/Off 및 4-point/Refitting을 비교함. 최종 데이터의 독립 Check Point로 평가함.

| 조건                   | 평균 오차(px, 0–1 / 1–2) | 최대 오차(px, 0–1 / 1–2) |
|------------------------|--------------------------|--------------------------|
| Normalized / 4-point   | 18.84 / 3.74             | 67.81 / 6.18             |
| Normalized / Refitting | 18.16 / 3.45             | 68.31 / 6.69             |
| Raw / 4-point          | 18.84 / 3.74             | 67.81 / 6.18             |
| Raw / Refitting        | 18.18 / 3.44             | 68.53 / 6.64             |

Refitting으로 평균 오차는 감소하였으나 최대 오차는 증가함. 정규화에 따른 실제 오차 차이는 미미함. 수치적 안정성과 평균 오차 감소를 고려하여 정규화 및 Refitting을 유지함.

### E4 — RANSAC 반복 횟수 및 Threshold (`--e4`)

`run_e4()`에서 20/100/500회 및 1/3/10px의 조합을 각각 10회 반복하여 Inlier 평균과 분산을 비교함.

| 반복 | Threshold(px) | 0–1 평균 / 분산 | 1–2 평균 / 분산 |
|-----:|--------------:|-----------------|-----------------|
|   20 |             1 | 31.30 / 310.81  | 29.10 / 105.09  |
|   20 |             3 | 87.80 / 1003.96 | 80.40 / 6.84    |
|   20 |            10 | 118.20 / 4.36   | 100.80 / 6.16   |
|  100 |             1 | 47.80 / 175.16  | 42.50 / 54.65   |
|  100 |             3 | 105.90 / 66.29  | 81.50 / 0.65    |
|  100 |            10 | 118.80 / 0.16   | 102.70 / 0.41   |
|  500 |             1 | 60.70 / 16.01   | 49.20 / 11.56   |
|  500 |             3 | 108.70 / 1.41   | 81.50 / 0.65    |
|  500 |            10 | 118.90 / 0.09   | 103.00 / 0.00   |

반복 횟수 증가에 따라 평균 Inlier 수가 증가하거나 유지되고 분산은 감소하거나 유지됨. 10px은 큰 오차도 허용할 수 있으므로 안정성과 오차 허용 범위를 고려하여 500회 및 3px를 유지함.

### E5 — Warping 및 Interpolation (`--e5`)

`run_e5()`에서 동일 Homography 및 Canvas로 4개 Warping/보간 조합을 비교함. Inverse Bilinear 유효 영역을 기준으로 Hole을 계산함.

| 방식               | Frame 0 | Frame 1 | Frame 2 |
|--------------------|--------:|--------:|--------:|
| Forward / Nearest  | 2739130 |       0 | 1686332 |
| Forward / Bilinear | 1598110 |       0 |  721189 |
| Inverse / Nearest  |       0 |       0 |       0 |
| Inverse / Bilinear |       0 |       0 |       0 |

Forward Bilinear에서 Hole이 감소하였으나 제거되지는 않음. Inverse 방식은 기준 유효 영역 내부에서 Hole이 발생하지 않음. 부드러운 보간을 고려하여 Inverse Bilinear를 선정함. 위 값은 Frame별 Hole이며 Panorama 전체의 합집합 Hole 수가 아님.

### E6 — Alpha Blending Band Width (`--e6`)

`run_e6()`에서 동일한 Warping 결과의 Band Width만 변경함.

| Band Width | 경계 평균 RGB 변화량 | 혼합 픽셀 비율 |
|------------|---------------------:|---------------:|
| 0px        |                14.01 |          0.00% |
| 10px       |                 7.06 |          1.40% |
| 50px       |                 7.15 |          7.28% |
| 200px      |                 7.21 |         29.34% |
| Full       |                 7.23 |         99.71% |

10px에서 Hard Seam 대비 RGB 변화량이 약 49.6% 감소하였으나 이후 Band 확대에 따른 추가 감소는 나타나지 않음. 혼합 픽셀 비율은 실제 Ghosting 발생량이 아님. 최종 Pipeline은 강의 기반 Full Blending을 유지함.

### E7 — Frame 간격 및 Chaining 오차 (`--e7`)

`run_e7()`에서 시작 Frame 0과 종료 Frame 300을 고정하고 5/15/30/60 Frame 간격을 비교함.

| 간격 | Frame 수 | 평균 Inlier | 종점 오차(px) | 상대 오차(px) |
|-----:|---------:|------------:|--------------:|--------------:|
|    5 |       61 |      466.93 |        610.43 |          0.00 |
|   15 |       21 |      388.15 |        551.71 |        153.04 |
|   30 |       11 |      298.50 |        503.23 |        331.91 |
|   60 |        6 |      201.20 |        435.87 |        552.12 |

간격이 증가하면 평균 Inlier 수가 감소하고 Chaining 횟수도 감소함. 종점 오차는 직접 매칭 기반 추정값이며 상대 오차는 5 Frame 간격 결과를 기준으로 함. 절대적인 정합 정확도 또는 최적 추출 간격을 단정하지 않음. 최종 Baseline은 기존 Overlap 기반 3장 선택을 유지함.

### E8 — Reference Frame (`--e8`)

`run_e8()`에서 동일 인접 Homography를 이용하여 첫 Frame과 중간 Frame을 비교함.

| 항목                        | First     | Middle    |
|-----------------------------|-----------|-----------|
| 기준 Frame                  | 0         | 1         |
| 첫 Frame 투영 면적 비율     | 1.00      | 3.90      |
| 마지막 Frame 투영 면적 비율 | 산정 불가 | 2.73      |
| Canvas 크기                 | 산정 불가 | 5113×1985 |
| Canvas 픽셀 수              | 산정 불가 | 10149305  |

First에서는 마지막 Frame의 동차 좌표 분모 부호가 변하여 유한한 Canvas를 확보하지 못함. Middle은 생성 가능하였으나 양 끝 Frame의 확대가 남음. 최종 Reference를 Middle로 확정함.

### E9 — Parallax 및 모델 한계 (`--e9`)

`run_e9()`에서 동일 Pipeline을 적용한 Set 1/2의 통계 및 Panorama를 비교함.

| 항목                  |       Set 1 |       Set 2 |
|-----------------------|------------:|------------:|
| Frame 수              |           3 |           2 |
| Matches               |         330 |         227 |
| Inliers               |         189 |          10 |
| Inlier Ratio          |      57.27% |       4.41% |
| Check Point 평균 오차 |     10.80px |    521.85px |
| Pipeline 실행         |        성공 |        성공 |
| 정합 품질             | 부분적 왜곡 | 심각한 왜곡 |

Set 2의 평균 오차가 약 48.3배 증가함. 이미지 생성 자체는 성공하였으나 정합 품질 측면에서는 실패로 판단함. 카메라 이동과 장면 깊이 차이로 단일 Homography의 가정이 성립하기 어려웠던 것으로 해석함. 촬영 시점에 따른 조명 및 환경 변화도 영향을 미쳤을 가능성이 있음.

## 12. 2026-12-16 — 최종 Pipeline 및 안정성 처리

| 단계       | 최종 설정                             | 선정 근거                           |
|------------|---------------------------------------|-------------------------------------|
| Detector   | SIFT                                  | 축소 조건에서의 강인성              |
| Descriptor | 강의 기반 Baseline SIFT               | 추가 기법의 일관된 개선 효과 미확인 |
| Matching   | Ratio 0.75                            | Inlier 수 및 비율 균형              |
| Homography | Normalized DLT + All-inlier Refitting | 수치적 안정성 및 평균 오차 감소     |
| RANSAC     | 500회, 3px                            | Inlier 수 안정성                    |
| Reference  | Middle Frame                          | 유효한 Canvas 확보                  |
| Warping    | Inverse + Bilinear                    | 기준 영역 내 Hole 방지              |
| Blending   | Full Alpha                            | 강의 기반 방식 유지                 |

| 추가 안정성 처리          | 목적                         | 최종 적용 |
|---------------------------|------------------------------|-----------|
| Rank 및 유한성 검사       | 퇴화된 H 전달 방지           | 유지      |
| Projective Horizon 검사   | 무한대 투영 방지             | 유지      |
| Canvas 2000만 픽셀 제한   | 과도한 메모리 할당 방지      | 유지      |
| Boolean Mask              | 유효한 검은색과 빈 영역 구분 | 유지      |
| RANSAC 경험적 기하학 필터 | 비정상 후보 사전 제외        | 비활성화  |

Set 1의 최종 Panorama 크기는 5113×1985임. 넓은 시야 확보에는 성공하였으나 평면 투영에 따른 양 끝 영상의 왜곡은 남아 있음. Set 2는 시차에 의한 정합 실패 사례로 보존함. 향후 Cylindrical/Spherical Warping, Bundle Adjustment 및 Multi-band Blending을 검토할 수 있음. 해당 방법들은 이번 최종 구현에 포함하지 않음.

## 13. 최종 개발 상태
### 13.1 재현 명령 및 결과 관리

프로젝트 최상위 폴더에서 가상환경을 활성화한 후 다음과 같이 실행하도록 구성함.

``` bash
source .venv/bin/activate
python main.py --set 1
python main.py --set 2
python experiments.py --e1a
python experiments.py --e1b
python experiments.py --e2
python experiments.py --e3
python experiments.py --e4
python experiments.py --e5
python experiments.py --e6
python experiments.py --e7
python experiments.py --e8
python experiments.py --e9
```

실험 결과는 `results/experiments/`, 최종 Panorama 및 통계는 `results/panoramas/`, 개발 기록은 `logs/`에서 관리함. 최종 E1b 결과 경로는 `results/experiments/E1b/gaussian_clipping/`으로 구분함. 위 명령은 제공된 프로젝트 구조 및 실험 코드에 따른 재현 안내이며 이번 문서 정리에서 전체 명령을 재실행한 것은 아님.

