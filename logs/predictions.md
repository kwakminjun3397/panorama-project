# Computer Vision Term Project — Prediction Log

## 1. 기록 개요

- 최초 작성일: 2026-12-15 (원본 일지에 명시된 날짜)
- 목적: 강의에서 학습한 알고리즘의 특성을 바탕으로 E1a~E9 정식 비교 실험의 결과를 예측함.
- 참고 자료: Lecture 3 (Resizing), Lecture 4 (Filters), Lecture 6 (Feature Descriptors), Lecture 7 (Panorama), 과제 안내문 및 Lowe(2004).
- 기록 방식: 실험별 목적, 조건, 평가 지표, 사전 예측 및 한계를 정리함.

최종 E1b의 실험 구성 변경은 별도 항목에 기록하며, 변경 후의 가설을 최초 작성일의 새로운 사전 예측으로 소급하지 않음.

## 2. 실험별 사전 예측

### E1a. Harris Detector vs. SIFT Detector

**목적:** 고정 Scale의 Harris Detector와 Scale Space 기반 SIFT Detector의 매칭 성능을 비교함.

**실험 조건 및 평가**

- Detector: Harris / SIFT
- 입력: 인접 이미지 및 1.5배, 2배, 3배 축소 이미지
- 통제 변수: 동일한 입력, SIFT Descriptor 구현, Lowe's Ratio Threshold 0.75
- 평가 지표: Correct Matches
- 참고: Lecture 6, pp. 60–78

| 조건 | Harris 예상 | SIFT 예상 |
|---|---|---|
| 인접 이미지 | 비교적 많은 정상 매칭 | 비교적 많은 정상 매칭 |
| Downscale 1.5 | 정상 매칭 감소 | 비교적 안정적 |
| Downscale 2 | 정상 매칭 추가 감소 | Harris보다 안정적 |
| Downscale 3 | 정상 매칭 크게 감소 | 감소하나 상대적으로 높은 대응력 |

**사전 예측:** Harris는 Translation 및 Rotation에 대응할 수 있으나 고정 Scale에서 검출하므로 크기 변화에 대한 불변성이 보장되지 않음. SIFT는 Gaussian Scale Space와 DoG의 공간·Scale 방향 26개 이웃을 이용하여 특징점을 검출하므로 축소 비율이 증가할수록 Harris보다 많은 정상 대응점을 확보할 것으로 예상함.

**한계:** 심한 축소에서는 이미지 정보 손실로 SIFT의 성능도 감소할 수 있음. 검출 개수, Descriptor의 Scale 처리 및 반복적인 영상 구조에 따라 SIFT가 항상 더 많은 Correct Matches를 확보하지는 않을 수 있음.

### E1b. SIFT Descriptor 개선

**목적:** 강의 기반 SIFT Descriptor의 한계를 분석하고 추가 개선 기법의 효과를 단계별 비교 및 Ablation Study로 평가함.

**공통 실험 조건**

- Detector: SIFT
- Downscale: 1.5, 2, 3
- Rotation: 15°, 30°, 90°
- Lowe's Ratio Threshold: 0.75
- Correct Match Tolerance: 2px
- 평가 지표: Correct Matches, Precision
- 참고: Lecture 3, pp. 26–29; Lecture 4, pp. 48–49; Lecture 6, pp. 84–92; Lowe(2004), §6.1

**강의 기반 Baseline:** 선택된 Scale의 16×16 Window에서 Gradient Magnitude 및 Orientation을 계산함. 36-bin Histogram으로 Dominant Orientation을 결정하고 방향을 보정한 후, 4×4 Cell의 8-bin Histogram을 연결하여 128차원 Descriptor를 생성하고 정규화함. Scale에 대응하는 Gradient 및 Window 처리는 Baseline의 필수 구현으로 분류하며 신규 개선 기법으로 간주하지 않음.

**기존 Baseline에 대한 사전 예측:** 회전 및 크기 변화에 일정 수준 대응할 것으로 예상함. 다만 정수 좌표 Sampling과 방향 Histogram의 양자화로 인해 변형에 따른 Descriptor 차이가 발생할 수 있음. 15° 및 30° 회전에서는 비정수 위치의 Sampling 오차가 발생할 가능성이 있으며, 90°는 정수 격자와 상대적으로 잘 대응하므로 회전 각도에 따라 성능이 반드시 단조 감소하지는 않을 것으로 예상함.

| 최초 개선 후보 | 사전 예측 |
|---|---|
| Gaussian Spatial Weighting | 중심부를 강조하여 주변부 변화에 대한 민감도가 감소할 것으로 예상함. |
| Bilinear Sampling | 비정수 좌표 Sampling 오차를 줄여 특히 15°, 30° 회전에서 매칭이 개선될 것으로 예상함. |
| Orientation Histogram Interpolation | 방향 Bin 양자화 오차를 줄여 Descriptor의 안정성이 증가할 것으로 예상함. |
| Descriptor Clipping 및 재정규화 | 특정 Gradient 성분의 과도한 영향을 줄여 조명 및 대비 변화에 대한 대응력이 개선될 것으로 예상함. |

#### E1b-1. 초기 Bilinear/Gaussian 실험의 사전 예측

Nearest Neighbor Sampling 대신 Bilinear Interpolation을 적용하면 좌표 반올림 오차가 감소하고, Gaussian Weighting을 적용하면 주변부 변화의 영향이 줄어들 것으로 예상함. 두 기법을 함께 적용하면 Correct Matches 또는 Precision이 증가할 가능성이 있다고 예상함.

반면 보간에 의해 Gradient가 약해지거나 주변부의 유용한 정보가 감소하여 성능이 저하될 가능성도 고려함. Baseline을 먼저 측정하고 개선 기법을 단계적으로 적용하며, 각 기법을 제거하여 성능 변화를 비교하도록 계획함.

#### E1b-2. 최종 Gaussian/Clipping 실험 구성

최종 E1b에서는 초기 Bilinear/Gaussian 비교 대신 Lowe(2004), §6.1의 Gaussian Weighting과 Descriptor Clipping을 비교하는 구성으로 변경함. 아래는 최종 코드 및 후속 개발 기록을 반영한 실험 구성임.

| 버전 | Gaussian Weighting | Descriptor Clipping |
|---|---|---|
| V0 Baseline | Off | Off |
| V1 Gaussian | On | Off |
| V2 Gaussian + Clipping | On | On |
| V3 Clipping | Off | On |

- Gaussian 표준편차: 8
- Clipping: L2 정규화된 Descriptor의 각 성분을 최대 0.2로 제한한 후 다시 L2 정규화함.
- Bilinear Sampling: 최종 비교 조건 전체에서 비활성화함.
- Ablation: V2에서 Gaussian을 제거한 V3, Clipping을 제거한 V1과 비교함.

**기존 가설의 적용:** 최초 후보별 예측에 근거하면 Gaussian은 주변부 변화의 영향을 줄이고, Clipping은 일부 Gradient 성분이 Descriptor를 과도하게 지배하는 현상을 완화할 것으로 기대할 수 있음. 두 기법의 결합이 매칭 성능을 높일 가능성이 있으나 유용한 정보가 약화되어 구별 능력이 감소할 가능성도 고려함.

**기록상 주의:** 위 최종 구성 및 결합 가설은 원본 후보별 예측과 후속 변경 내용을 구분하여 정리한 것임. 최종 구성의 별도 사전 예측 작성 시각은 원본 일지에서 확인되지 않으므로 최초 작성일로 소급하지 않음. 실제 평가 조건은 축소·회전이며, 조명 및 대비 변화에 대한 직접적인 검증은 포함하지 않음.

**공통 Ablation 예측:** 개선 기법을 제거하면 해당 기법이 대응하는 변형 조건에서 Correct Matches 또는 Precision이 감소할 것으로 예상함. 다만 기법 간 상호작용으로 제거 후 오히려 성능이 증가할 가능성도 존재함. 성능 개선에 실패한 조건도 기록함.

### E2. Lowe's Ratio Test

**목적:** Ratio Threshold가 매칭 개수, Inlier Ratio 및 이론적인 필요 RANSAC 반복 횟수에 미치는 영향을 비교함.

- 조건: Off, 0.6, 0.75, 0.9
- 통제 변수: Set 1, SIFT Detector, Lecture-based Baseline Descriptor, RANSAC 500회, Reprojection Threshold 3px, Coordinate Normalization 및 All-inlier Refitting 적용
- 평가 지표: Matches, Inliers, Inlier Ratio, Required RANSAC Iterations
- 참고: Lecture 6, pp. 93–95; Lecture 7 (RANSAC)

| Ratio Threshold | 예상 Matches | 예상 Inlier Ratio | 예상 필요 반복 횟수 |
|---|---|---|---|
| Off | 가장 많음 | 낮음 | 많음 |
| 0.9 | 많음 | 비교적 낮음 | 비교적 많음 |
| 0.75 | 중간 | 비교적 높음 | 비교적 적음 |
| 0.6 | 가장 적음 | 높을 가능성 | 적을 가능성 |

**사전 예측:** 첫 번째 및 두 번째 최근접 Descriptor의 거리 비율을 이용하여 모호한 대응점을 제거함. 동일한 Descriptor에서 Threshold가 증가할수록 Matches가 감소하지 않을 것으로 예상함. Inlier Ratio가 높아지면 정상 대응점 4개를 선택할 확률이 증가하여 목표 신뢰도에 필요한 반복 횟수가 감소할 것으로 예상함.

필요 반복 횟수는 `N = ceil(log(1 − p) / log(1 − w⁴))`로 추정함. p는 목표 신뢰도(99%), w는 Inlier Ratio임.

**한계:** 0.6에서는 정상 대응점까지 제거되어 Homography 추정이 불안정해질 수 있으며, 0.75가 매칭 개수와 Inlier Ratio 사이에서 균형을 제공할 것으로 예상함. 0.9에서는 Outlier가 상대적으로 많이 포함될 가능성이 있음.

### E3. Homography — Coordinate Normalization / Refitting

**목적:** 좌표 정규화와 전체 Inlier 기반 재추정이 Homography의 정확성에 미치는 영향을 비교함.

- 평가: 각 인접 이미지 쌍에서 수작업으로 지정한 5개 Check Point의 평균 Reprojection Error
- 참고: Lecture 7, pp. 38–41, 52–63; 과제 안내문

| 조건 | Normalization | Refitting | 예상 결과 |
|---|---|---|---|
| A | Off | Off | 상대적으로 높은 오차 |
| B | On | Off | 수치 안정성 개선 |
| C | Off | On | 개별 대응점 오차의 영향 감소 |
| D | On | On | 가장 낮은 평균 오차 예상 |

**사전 예측:** DLT의 좌표 정규화는 수치적 불안정성을 줄이며, 4개 대응점 대신 전체 Inlier를 이용한 Refitting은 개별 대응점 위치 오차에 대한 민감도를 줄일 것으로 예상함. 두 방법을 함께 적용한 조건에서 독립 Check Point의 평균 오차가 가장 작을 것으로 예상함.

**한계:** 잘못된 Inlier가 포함되면 Refitting 이후에도 오차가 증가할 수 있음.

### E4. RANSAC Iterations / Inlier Threshold

**목적:** RANSAC 반복 횟수와 Inlier Threshold에 따른 추정 안정성을 비교함.

- Iterations: 20, 100, 500
- Inlier Threshold: 1px, 3px, 10px
- 반복: 조건별 10회, 총 9개 조건(이미지 쌍당 90회)
- 평가: Inlier 개수의 평균 및 분산
- 참고: Lecture 7, pp. 44–64

| 변수 | 값 | 사전 예측 |
|---|---|---|
| Iterations | 20 / 100 / 500 | 반복 횟수 증가에 따라 평균 Inlier 개수 증가 또는 수렴, 분산 감소 예상 |
| Threshold | 1px | 엄격한 조건으로 Inlier 개수 감소 예상 |
| Threshold | 3px | 정확성과 안정성의 균형 예상 |
| Threshold | 10px | Inlier 증가, 잘못된 대응점 포함 가능성 증가 |

**사전 예측:** 반복 횟수가 많을수록 정상 대응점으로 구성된 샘플을 선택할 가능성이 높아짐. 500회 및 3px 조건에서 안정성과 정확성 사이의 균형을 확보할 것으로 예상함.

**한계:** Inlier 개수 증가가 Homography 정확도 향상을 의미하지는 않음. 실패한 실행은 정상 측정값으로 대체하지 않고 별도로 기록함.

### E5. Forward / Inverse Warping

**목적:** Warping 방향과 보간 방식에 따른 Hole 개수를 비교함.

- 통제 변수: 동일한 Homography 및 Canvas
- 평가: 공통 투영 유효 영역 내부의 Hole 개수
- 참고: Lecture 7, pp. 30–35; Lecture 3, pp. 26–30

| 조건 | 예상 Hole | 예상 영상 특성 |
|---|---|---|
| Forward + Nearest | 많음 | 빈 픽셀 및 불연속 |
| Forward + Bilinear Splatting | 감소하거나 동일 | 가중치 분배로 빈 영역 감소 |
| Inverse + Nearest | 거의 없음 | 계단 현상 가능 |
| Inverse + Bilinear | 거의 없음 | 상대적으로 부드러운 영상 |

**사전 예측:** Forward Warping은 원본 픽셀을 출력 좌표로 이동하므로 중복 투영 및 Hole이 발생할 수 있음. Bilinear Splatting은 주변 출력 픽셀에 가중치를 분배하여 Hole을 줄일 것으로 예상함. Inverse Warping은 출력 픽셀에서 원본 좌표를 계산하므로 유효 영역 내부의 Hole이 거의 발생하지 않을 것으로 예상함.

**측정 원칙:** 검은색 픽셀 자체를 Hole로 간주하지 않고 공통 투영 유효 영역 및 Warping Mask를 이용함. Nearest와 Bilinear의 Hole 개수가 같더라도 시각적 품질은 다를 수 있음.

### E6. Alpha Blending Band Width

**목적:** 중첩 영역의 혼합 폭에 따른 Seam Visibility와 Ghosting의 변화를 비교함.

- 조건: 0, 10, 50, 200px, 전체 중첩 영역(Full)
- 통제 변수: 동일한 Homography, Canvas, Inverse Bilinear Warping
- 참고: Lecture 7, p. 36 (`I = αI₁ + (1 − α)I₂`)

| Band Width | 예상 Seam Visibility | 예상 혼합에 의한 Ghosting 범위 |
|---|---|---|
| 0 | 높음 | 혼합에 의한 Ghosting 없음 |
| 10px | 비교적 높음 | 좁음 |
| 50px | 감소 | 제한적 |
| 200px | 낮아질 가능성 | 넓어질 가능성 |
| Full | 자연스러운 밝기 변화 예상 | 넓어질 가능성 |

**사전 예측:** 혼합 폭이 증가할수록 밝기 차이가 부드럽게 연결되어 경계가 덜 드러날 것으로 예상함. 정렬이 부정확한 경우 혼합 영역이 넓어지면서 이중 윤곽이 더 넓게 발생할 가능성이 있음.

**기존 관찰에 근거한 가설:** 초기 Set 1 개발 결과에서 일부 정렬 오류가 관찰되었으므로, 약 50px의 제한된 혼합 영역이 Full Blending보다 좋은 시각적 결과를 제공할 가능성이 있다고 판단함.

### E7. Frame Interval

**목적:** 프레임 간격에 따른 인접 매칭 성능과 Homography Chaining의 누적 오차를 비교함.

- 조건: Every 5 / 15 / 30 / 60 Frames
- 통제 변수: 동일한 시작·종료 프레임, 공통 좌표계 및 검증 기준, 동일한 Detector, Descriptor, Matching, RANSAC 설정
- 평가: 인접 프레임 쌍별 Inlier 개수 및 마지막 프레임의 누적 오차
- 참고: Lecture 6, pp. 84–95; Lecture 7, pp. 38–64

| Interval | 예상 인접 이미지 유사성 | 예상 Inliers | 예상 Chaining 횟수 |
|---|---|---|---|
| 5 | 매우 높음 | 많음 | 매우 많음 |
| 15 | 높음 | 비교적 많음 | 많음 |
| 30 | 비교적 높음 | 감소 | 중간 |
| 60 | 상대적으로 낮음 | 감소 가능 | 적음 |

**사전 예측:** 간격이 작으면 인접 이미지의 변화량이 감소하여 매칭이 안정적일 가능성이 높으나, Homography 연결 횟수가 증가하여 작은 추정 오차가 누적될 수 있음. 간격이 지나치게 크면 중첩 영역 감소로 대응점 확보가 어려울 수 있음.

따라서 15 또는 30프레임 간격에서 누적 오차가 비교적 작을 것으로 예상함.

### E8. Reference Frame

**목적:** 기준 프레임 선택에 따른 투영 변형 및 Canvas 크기의 차이를 분석함.

- 조건: First Frame / Middle Frame
- 통제 변수: 동일한 Pairwise Homography
- 평가: 양쪽 끝 이미지의 면적 확대율, Canvas 크기, 투영 가능 여부
- 참고: Lecture 7, pp. 22–29

| 항목 | First Reference 예상 | Middle Reference 예상 |
|---|---|---|
| 첫 이미지 변형 | 없음 | 발생 가능 |
| 마지막 이미지 변형 | 상대적으로 큼 | 상대적으로 감소 |
| 최대 면적 확대율 | 높을 가능성 | 낮을 가능성 |
| Canvas 크기 | 커질 가능성 | 작아질 가능성 |
| Projective Horizon 위험 | 상대적으로 높음 | 상대적으로 낮음 |

**사전 예측:** 첫 Frame을 기준으로 설정하면 마지막 이미지의 변환 범위가 커져 Perspective Distortion이 심해질 수 있음. Middle Frame은 양쪽 끝 이미지의 변환 범위를 분산하여 최대 투영 변형을 줄일 것으로 예상함.

**한계:** 기준 Frame 변경만으로 잘못된 Homography 또는 누적 정렬 오차가 제거되지는 않음. 유효한 투영이 불가능한 경우 실패로 별도 기록함.

### E9. Parallax

**목적:** 카메라 위치 이동에 따른 시차가 단일 Homography 기반 Panorama Pipeline에 미치는 영향을 분석함.

- Set 1: 카메라 위치를 최대한 유지하며 회전
- Set 2: 카메라 수평 위치 이동
- 통제 변수: SIFT Detector, Lecture-based Baseline Descriptor, Ratio Threshold 0.75, RANSAC 500회 및 3px, Coordinate Normalization 및 All-inlier Refitting, Middle Reference, Inverse Bilinear Warping, Full Overlap Blending
- 평가: Matches, Inliers, Inlier Ratio, Check Point Reprojection Error, 정렬 오류 및 Ghosting
- 참고: Lecture 7, pp. 22–25, 38–44

| 평가 항목 | Set 1 예상 | Set 2 예상 |
|---|---|---|
| Homography 적용 가능성 | 비교적 높음 | 낮아질 가능성 |
| Inlier Ratio | 비교적 높음 | 낮아질 가능성 |
| Reprojection Error | 비교적 낮음 | 증가할 가능성 |
| Ghosting | 일부 발생 가능 | 증가할 가능성 |
| 가까운 물체 정렬 | 비교적 안정적 | 큰 정렬 오류 가능 |
| Panorama 생성 | 비교적 안정적 | 실패 가능 |

**사전 예측:** 카메라 위치가 이동하면 깊이에 따라 물체의 영상 내 이동량이 달라지는 Parallax가 발생함. 서로 다른 깊이의 물체를 하나의 Homography로 동시에 정렬하기 어려우며, 가까운 물체의 중복 윤곽과 위치 불일치가 발생할 것으로 예상함.

RANSAC이 특정 깊이 또는 평면을 중심으로 모델을 추정하더라도 다른 깊이의 물체에서 정렬 오류가 남을 수 있음. Alpha Blending으로 시차에 따른 기하학적 정렬 오류를 근본적으로 해결하기 어려울 것으로 예상함.

## 3. 공통 실험 원칙
- 비교 변수 이외의 알고리즘 및 파라미터를 동일하게 유지함.
- 실제 측정 데이터를 기반으로 각 실험의 표와 그림을 작성함.
- 알고리즘의 Inlier와 실제 정답 대응점(Correct Match)을 구분함.
- 실패한 실행 및 사전 예측과 다른 결과도 삭제하지 않음.
- 실제 결과를 확인한 이후 최초 예측을 수정하지 않음.
- E1b의 추가 개선 기법 및 참고 자료의 출처를 기록함.
- 실제 결과 및 예측과의 차이는 `development_log.md`, 실험 결과 파일 및 최종 보고서에서 분석함.

