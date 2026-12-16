# Homography 기반 이미지 파노라마 구현 및 단계별 성능 비교 분석

**Computer Vision Term Project — Panorama Stitching**

- 소속: 인하대학교 인공지능공학과
- 작성자: 곽민준
- 개발 기간: 2026.12.14–2026.12.16
- 개발 환경: macOS / MacBook Air / Visual Studio Code / Python

## 1. 프로젝트 소개

스마트폰으로 직접 촬영한 영상에서 Frame을 추출하고, 강의에서 학습한 컴퓨터 비전 알고리즘을 NumPy 기반으로 구현하여 파노라마를 생성하는 프로젝트이다.

카메라 위치를 최대한 고정하고 회전한 Set 1과 카메라를 측면으로 이동한 Set 2를 비교하여 단일 Homography의 적용 조건과 시차(Parallax)에 따른 한계를 분석한다. 또한 E1a~E9의 총 10개 비교 실험을 통해 각 단계의 알고리즘 및 파라미터 선택이 정합 성능에 미치는 영향을 평가한다.

핵심 알고리즘은 기능별로 직접 구현하였다. OpenCV는 이미지·영상 입출력, 색상 변환, 제공된 평가 코드 및 독립적인 교차 검증에 활용하였으며, 완성된 Panorama Stitching 기능은 제출용 Pipeline에 사용하지 않았다.

## 2. 최종 결과

### Set 1 — 카메라 회전

![Set 1 Panorama](results/panoramas/set1.png)

### Set 2 — 카메라 측면 이동

![Set 2 Panorama](results/experiments/E9/set2.png)

| 평가 항목                           |                    Set 1 |                         Set 2 |
|-------------------------------------|-------------------------:|------------------------------:|
| 입력 Frame 수                       |                        3 |                             2 |
| Matches                             |                      330 |                           227 |
| Inliers                             |                      189 |                            10 |
| Inlier Ratio                        |                   57.27% |                         4.41% |
| Check Point 평균 Reprojection Error |                 10.80 px |                     521.85 px |
| 정합 결과                           | 파노라마 생성, 일부 왜곡 | 이미지 생성, 심각한 정합 오류 |

위 수치는 최종 보고서 및 개발 일지에 기록된 E9 결과이다. 상세 통계는 `results/experiments/E9/summary.csv`와 `results/experiments/E9/results.csv`를 참조한다.

Set 2는 이미지 생성 자체에는 성공하였으나, 서로 다른 깊이의 물체에서 발생하는 시차로 인해 정합 품질 측면에서 실패하였다. 실패 결과를 인위적으로 보정하지 않고 분석 대상으로 보존하였다.

## 3. 프로젝트 구조

아래는 최종 제출에 필요한 주요 파일 및 폴더의 구성이다. 중간 검증 파일이나 보조 결과는 생략하였다.

``` text
panorama-project/
├── main.py                         # 최종 Panorama 실행
├── experiments.py                  # E1a~E9 비교 실험
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── filters.py                  # Gaussian, Convolution, Gradient
│   ├── harris.py                   # Harris Detector
│   ├── sift_detector.py            # Scale Space, DoG, Keypoint
│   ├── sift_descriptor.py          # Orientation, 128-D Descriptor
│   ├── matching.py                 # Nearest Neighbor, Ratio Test
│   ├── homography.py               # DLT, Normalization, Reprojection
│   ├── ransac.py                   # RANSAC, All-inlier Refitting
│   ├── chaining.py                 # Homography Chaining
│   ├── warping.py                  # Canvas, Forward/Inverse Warping
│   ├── blending.py                 # Alpha Blending
│   └── panorama.py                 # 전체 Pipeline 통합
├── scripts/
│   ├── extract_frames.py           # 제공 Frame 추출 코드
│   └── test_pairs.py               # 제공 합성 변환 평가 코드
├── data/
│   ├── videos/
│   │   ├── set1.mp4                # Set 1 선정 원본
│   │   ├── set1_trimmed.mp4        # Set 1 최종 실험 영상
│   │   └── set2.mp4                # Set 2 선정 원본
│   ├── set1/                       # Frame 3장, summary.json,
│   │                               # manifest.csv, checkpoints.json
│   ├── set2/                       # Frame 2장, 동일 메타데이터
│   └── set1_e7_every5/             # E7에서 생성하는 Frame 및 통계
├── results/
│   ├── panoramas/                  # 최종 Panorama와 통계 JSON
│   └── experiments/
│       ├── E1a/
│       ├── E1b/gaussian_clipping/
│       ├── E2/
│       ├── E3/
│       ├── E4/
│       ├── E5/
│       ├── E6/
│       ├── E7/
│       ├── E8/
│       └── E9/
├── logs/
│   ├── development_log.md
│   └── predictions.md
└── report/                         # 최종 보고서 PDF
```

## 4. 개발 환경 및 설치

필요 라이브러리: NumPy, OpenCV (`opencv-python`), Matplotlib. Python 표준 라이브러리도 사용한다.

프로젝트 최상위 폴더에서 다음 명령을 실행한다. 아래 명령은 macOS 기준이다.

``` bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

기존 가상환경이 있는 경우에는 새로 생성하지 않고 활성화하면 된다.

``` bash
source .venv/bin/activate
```

## 5. 데이터 및 촬영 조건

### 5.1 촬영 데이터

| 항목          | Set 1 (최종)            | Set 2               |
|---------------|-------------------------|---------------------|
| 촬영 장비     | Samsung Galaxy S25+     | Samsung Galaxy S25+ |
| 촬영 방식     | 삼각대 기반 제자리 회전 | 측면 이동           |
| 원본 해상도   | 1920×1080               | 1920×1080           |
| FPS           | 약 30                   | 약 30               |
| 실험 영상     | `set1_trimmed.mp4`      | `set2.mp4`          |
| 추출 해상도   | 1280×720                | 1280×720            |
| 목표 Overlap  | 0.6                     | 0.6                 |
| 최종 Frame 수 | 3                       | 2                   |

Set 1의 최초 선정 영상(`set1.mp4`)은 약 73.5°의 추정 회전 범위를 가졌으나, 평면 투영 과정에서 Projective Horizon 오류가 발생하였다. 이에 촬영 구간을 조정한 `set1_trimmed.mp4`를 최종 입력으로 사용하였다. 최종 영상의 추정 회전 범위는 약 59.9°이다.

회전각과 회전 속도는 영상 기반 추정값이며, 목표 Overlap은 실제 기하학적 중첩률을 보장하지 않는다. 세부 촬영 설정과 데이터 선정 과정은 최종 보고서 및 개발 일지에 기록하였다.

### 5.2 원본 영상 접근

영상이 GitHub 저장소에 포함되어 있지 않은 경우 아래 공유 링크에서 내려받아 `data/videos/`에 지정된 파일명으로 배치한다.

| 파일명             | 공유 링크                           |
|--------------------|-------------------------------------|
| `set1.mp4`         | **\[https://drive.google.com/file/d/1gCa8oJBb-04xH6czE-RRhycWlydQOd6r/view?usp=sharing\]** |
| `set1_trimmed.mp4` | **\[https://drive.google.com/file/d/1n4cLmZhVA9qB_PbcOl8bclv0vxZaVZm6/view?usp=sharing\]** |
| `set2.mp4`         | **\[https://drive.google.com/file/d/1L67HPyWmfyMrA6XazrI-lOJovOwwa_Jj/view?usp=sharing\]** |

세 파일을 모두 저장소에 포함하는 경우에는 위 표 대신 해당 상대 경로를 링크하면 된다. E7 재실행에는 특히 `set1_trimmed.mp4`가 필요하다.

### 5.3 Frame 추출 (선택)

제출된 Frame과 Check Point가 이미 있는 경우에는 이 단계를 건너뛰고 바로 6절을 실행한다.

원본 영상에서 Frame을 다시 추출하려면 다음 명령을 사용한다.

``` bash
python scripts/extract_frames.py data/videos/set1_trimmed.mp4 --set 1 --overlap 0.6 --long-side 1280 --out data/set1
python scripts/extract_frames.py data/videos/set2.mp4 --set 2 --overlap 0.6 --long-side 1280 --out data/set2
```

`summary.json`에는 영상 통계 및 선택된 원본 Frame 번호가 저장되고, `manifest.csv`에는 Frame별 분석 결과가 저장된다.

**주의:** 추출 스크립트는 출력 폴더의 기존 `frame_*.jpg` 및 `frame_*.png`를 삭제한 후 새 Frame을 저장한다. 기존 Frame과 Check Point를 백업하고, 재추출 후 Frame 번호·순서·해상도가 동일한지 확인해야 한다. 입력이 변경되면 Check Point도 다시 지정해야 한다.

### 5.4 수작업 Check Point

`data/set1/checkpoints.json` 및 `data/set2/checkpoints.json`에는 각 인접 Frame 쌍에 대해 직접 지정한 5개의 대응점이 저장된다.

각 쌍의 키는 `0-1`, `1-2` 등의 형태이며, 각 대응점은 `[x, y, x_prime, y_prime]` 형식이다. 좌표는 추출 이미지(1280×720)의 픽셀 좌표를 기준으로 한다.

RANSAC의 Inlier와 별개로 지정한 Check Point를 사용하여 Reprojection Error를 평가한다. E1a의 인접 Frame 매칭 평가는 이 Check Point로 추정한 Homography를 이용한 근사 평가이며, 합성 축소·회전 영상에서는 알려진 변환을 사용한다.

## 6. Panorama 실행

프로젝트 최상위 폴더에서 가상환경을 활성화한 후 실행한다.

``` bash
python main.py --set 1
python main.py --set 2
```

최종 결과는 `results/panoramas/`에 저장되도록 구성하였다.

- `set1.png`, `set1_stats.json`: Set 1 Panorama 및 통계
- `set2.png`, `set2_stats.json`: Set 2 Panorama 및 통계

E9에서 별도로 생성하는 Set 2 비교 결과는 `results/experiments/E9/`에 저장된다.

## 7. Panorama Pipeline

``` mermaid
flowchart TD
    A[Video Capture] --> B[Frame Extraction]
    B --> C[Grayscale and Filtering]
    C --> D[SIFT Detector]
    D --> E[SIFT Descriptor]
    E --> F[Nearest Neighbor and Ratio Test]
    F --> G[Normalized DLT and RANSAC]
    G --> H[All-inlier Refitting]
    H --> I[Homography Chaining]
    I --> J[Canvas and Inverse Bilinear Warping]
    J --> K[Alpha Blending]
    K --> L[Panorama and Statistics]
```

### 최종 설정

| 단계            | 설정                                     |
|-----------------|------------------------------------------|
| Frame 선택      | 목표 Overlap 0.6                         |
| Detector        | SIFT, 2 Octaves                          |
| Descriptor      | 강의 기반 128차원 SIFT, L2 Normalization |
| Matching        | Nearest Neighbor, Lowe's Ratio 0.75      |
| Homography      | Coordinate Normalization + DLT (SVD)     |
| RANSAC          | 500 Iterations, 3 px Threshold           |
| Refitting       | All-inlier Refitting                     |
| Reference Frame | Middle Frame                             |
| Warping         | Inverse Warping + Bilinear Interpolation |
| Blending        | Full-overlap Alpha Blending              |
| Canvas 제한     | 최대 20,000,000 픽셀                     |

E1b에서 비교한 Gaussian Weighting과 Descriptor Clipping은 최종 Baseline에 적용하지 않았다. RANSAC의 추가적인 경험적 기하학 필터도 최종 Baseline에서는 비활성화하였다. 유효하지 않은 행렬 및 Canvas를 방지하기 위한 Rank·유한성·Projective Horizon 검사와 Boolean Mask는 유지하였다.

## 8. 비교 실험 재현

각 실험은 `experiments.py`의 단일 명령행 옵션으로 실행한다. E5, E6, E8, E9는 저장된 Set 1 Baseline 통계 또는 결과 이미지를 사용하므로 **먼저 `python main.py --set 1`을 성공적으로 실행**해야 한다.

| 실험 | 실행 명령                     | 비교 내용                                           |
|------|-------------------------------|-----------------------------------------------------|
| E1a  | `python experiments.py --e1a` | Harris vs. SIFT, 인접 및 축소 영상                  |
| E1b  | `python experiments.py --e1b` | Gaussian Weighting, Descriptor Clipping 및 Ablation |
| E2   | `python experiments.py --e2`  | Ratio Off / 0.6 / 0.75 / 0.9                        |
| E3   | `python experiments.py --e3`  | Normalization 및 All-inlier Refitting               |
| E4   | `python experiments.py --e4`  | Iterations 20/100/500, Threshold 1/3/10 px          |
| E5   | `python experiments.py --e5`  | Forward/Inverse, Nearest/Bilinear                   |
| E6   | `python experiments.py --e6`  | Band Width 0/10/50/200 px/Full                      |
| E7   | `python experiments.py --e7`  | Frame Interval 5/15/30/60                           |
| E8   | `python experiments.py --e8`  | First vs. Middle Reference                          |
| E9   | `python experiments.py --e9`  | Set 1 vs. Set 2, Parallax                           |

전체 실험을 순서대로 재현하려면 다음 명령을 실행한다. E4와 E7은 반복 계산량이 많아 실행 시간이 길어질 수 있다.

``` bash
python main.py --set 1
python main.py --set 2
for experiment in e1a e1b e2 e3 e4 e5 e6 e7 e8 e9; do
    python experiments.py --"$experiment" || break
done
```

재실행 시 기존 결과 파일이 덮어써질 수 있으므로 결과를 별도로 저장해야 한다.

### 8.1 E1b 최종 버전

최종 보고서의 E1b는 초기 Bilinear/Gaussian 실험이 아닌 **Gaussian Weighting / Descriptor Clipping** 실험을 기준으로 한다.

| Version     | Gaussian | Clipping | Correct Matches | Precision |
|-------------|----------|----------|----------------:|----------:|
| V0 Baseline | Off      | Off      |            1330 |    78.10% |
| V1 Gaussian | On       | Off      |            1312 |    77.50% |
| V2 Combined | On       | On       |            1305 |    78.19% |
| V3 Clipping | Off      | On       |            1320 |    77.83% |

위 집계는 3개 축소 및 3개 회전 조건의 전체 Matches와 Correct Matches를 합산한 값이다. Precision은 전체 Correct Matches를 전체 Matches로 나누어 계산하였다.

``` bash
python experiments.py --e1b
```

결과 위치: `results/experiments/E1b/gaussian_clipping/`

주요 파일: `results.csv`, `results.json`, `summary.csv`, `ablation.csv`, `correct_matches.png`, `precision.png`.

Baseline만 측정하는 `--e1b-baseline` 옵션도 제공한다. 최종 E1b를 재현하려면 Gaussian/Clipping이 반영된 최신 `experiments.py`를 사용해야 한다.

### 8.2 E7 재현 시 주의 사항

E7은 `data/set1/summary.json`에 기록된 영상 경로를 읽고, 원본 영상을 5 Frame 간격으로 다시 추출한 뒤 15/30/60 Frame 간격의 부분집합을 구성한다. 따라서 추출된 Frame만으로는 현재 E7 코드를 그대로 재실행할 수 없으며, 최종 Set 1 영상이 필요하다.

동일 시작·종료 Frame을 사용한다. 별도의 `data/set1_e7_endpoint_checkpoints.json`이 없으면 직접 첫–마지막 Frame 매칭의 RANSAC Inlier를 대리 평가 기준으로 사용한다. 이 경우 종점 오차는 독립적인 Ground Truth 오차가 아니다. 평가 기준을 변경하면 기존 결과와 직접 비교하기 어려우므로 제출 시 사용한 조건을 유지한다.

## 9. 실험 결과 및 분석 요약

| 실험 | 주요 관찰 및 최종 선택                                                                 |
|------|----------------------------------------------------------------------------------------|
| E1a  | 축소 조건에서 SIFT가 Harris보다 많은 Correct Matches 확보. 최종 SIFT 유지              |
| E1b  | Gaussian/Clipping 조합의 Precision 개선은 미미하고 Correct Matches 감소. Baseline 유지 |
| E2   | 0.6은 Inlier Ratio가 높으나 0.75는 더 많은 Inlier 확보. 0.75 유지                      |
| E3   | Refitting 후 평균 오차 감소, 정규화에 따른 오차 차이는 미미. 둘 다 유지                |
| E4   | 반복 횟수 증가에 따라 Inlier 수의 분산 감소 또는 유지. 500회/3 px 선정                 |
| E5   | Inverse 방식은 기준 유효 영역 내 Hole 0. Inverse Bilinear 선정                         |
| E6   | 10 px에서 경계 RGB 변화량 감소, 이후 추가 개선 없음. Full Blending 유지                |
| E7   | 간격이 작을수록 평균 Inlier 증가, Chaining 횟수도 증가. Overlap 기반 입력 유지         |
| E8   | First Reference에서 유한 Canvas 확보 실패. Middle Reference 선정                       |
| E9   | Set 2의 낮은 Inlier Ratio와 큰 Check Point 오차로 단일 Homography의 한계 확인          |

E6의 혼합 픽셀 비율은 실제 Ghosting 발생량을 직접 측정한 지표가 아니며, E7의 종점 오차 역시 대리 평가 기준에 따른 한계가 있다. 세부 수치와 사전 예측의 차이는 최종 보고서와 실험별 CSV/JSON에서 확인할 수 있다.

## 10. 개발 기록 및 보고서

- [개발 일지 (Development Log)](logs/development_log.md): 날짜별 구현, 실패 및 수정 과정
- [실험 전 예측 (Prediction Log)](logs/predictions.md): E1a~E9 사전 가설 및 후속 변경 기록
- [최종 보고서 폴더](report/): 실험 결과 및 종합 분석


## 11. 참고 자료

- Computer Vision Term Project 과제 안내문 및 제공 `extract_frames.py`, `test_pairs.py`.
- Computer Vision, Lecture 3: Resizing.
- Computer Vision, Lecture 4: Filters and Convolution.
- Computer Vision, Lecture 6: Feature Descriptors.
- Computer Vision, Lecture 7: Panorama.
- Lowe, D. G. (2004). Distinctive Image Features from Scale-Invariant Keypoints. *International Journal of Computer Vision*, 60, 91–110. [논문 PDF](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf).
