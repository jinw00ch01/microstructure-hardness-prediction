# 합성 미세구조 이미지 경도 예측

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-timm-EE4C2C?logo=pytorch&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-CatBoost-2E7D32)
![scikit-image](https://img.shields.io/badge/scikit--image-OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Public RMSE](https://img.shields.io/badge/Public%20RMSE-9.9433-1a7f52)
![Private RMSE](https://img.shields.io/badge/Private%20RMSE-10.6187-1a7f52)
![Rank](https://img.shields.io/badge/Rank-30%20%2F%20414-2f6f9f)

> 256×256 흑백 합성 미세구조 이미지 한 장에서 경도 대용값(HV)을 예측한다.
> 노이즈로 결정립 경계가 지워진 이미지는 깨끗한 이미지를 열화시켜 학습한 판독기 CNN으로 읽었고, 제출 파일은 사전 등록과 nested CV를 통과한 것만 냈다.

데이커(daker.ai) 해커톤 · 2026-10-05 ~ 2026-10-19 · 개인 참가 · 30위 / 414팀

**바로 가기** · [개발 기록과 전체 제출 표](docs/development-log.md) · [최종 파일 빌드 순서](pipeline/README.md) · [전체 실험 표](experiments/LEADERBOARD.md) · [날짜별 진행 기록](notes/RESUME.md) · [GPU 학습 계획서](notes/handoff/laptop-gpu.md) · [그림 스크립트](tools/report_figures.py)

<p align="center"><img src="docs/images/lb_progress.png" alt="제출 순서별 Public RMSE" width="900"><br><sub>점수를 확인한 제출 51회의 public RMSE. 검은 선은 그때까지의 최고점이고 초록 점선은 목표였던 10.0이다. 오른쪽 위는 31번째 제출부터 확대한 것이다.</sub></p>

---

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [해결한 문제](#2-해결한-문제)
3. [시스템 구성](#3-시스템-구성)
4. [동작 흐름](#4-동작-흐름)
5. [핵심 기술](#5-핵심-기술)
6. [주요 설계 결정](#6-주요-설계-결정)
7. [문제 해결 사례](#7-문제-해결-사례)
8. [검증 결과](#8-검증-결과)
9. [담당 역할](#9-담당-역할)
10. [빠른 시작](#10-빠른-시작)
11. [리포지토리 구조](#11-리포지토리-구조)
12. [문서 지도](#12-문서-지도)
13. [한계와 다음 단계](#13-한계와-다음-단계)
- [부록: 대회 규칙 준수](#부록-대회-규칙-준수)

---

## 1. 프로젝트 개요

| 항목 | 내용 |
|---|---|
| 대회 | 데이커(daker.ai) 해커톤 「2D 합성 미세구조 이미지로부터 경도(hardness) 대용값 예측」 |
| 기간 | 2026-10-05 ~ 2026-10-19 10:00 KST, 15일 |
| 참가 형태 | 개인 (개인으로만 참가할 수 있는 대회) |
| 입력과 출력 | 256×256 8비트 흑백 이미지 한 장을 받아 경도 대용값(HV)을 낸다. 평가는 RMSE |
| 데이터 | train 500장(정답 있음), test 1,000장. Public 점수는 test의 30%(300장), private 점수는 나머지 700장으로 매긴다 |
| 목표 | Public RMSE 10 이하. 10-15에 9.9868로 처음 넘었다 |
| 최종 제출 | `blend_v40b8a4` |
| 결과 | Public 9.9433, Private 10.6187, 30위 / 414팀 |
| 규모 | 기본 실험 71건, 점수를 확인한 제출 51회, `src/` 약 10,600줄, `pipeline/` 스크립트 115개 |
| 작업 방식 | 목표, 제출 파일 선택, GPU 배분은 내가 정했다. 구현과 실험은 역할을 나눈 Claude Code 에이전트가 했다 ([9장](#9-담당-역할)) |
| 기술 | Python, PyTorch, timm, LightGBM, CatBoost, scikit-learn, scikit-image, OpenCV, SciPy |

정답은 재료과학의 경향을 본떠 합성한 값이다. 공식 설명 자료에 따르면 결정립 크기(Hall-Petch), 어두운 상(2상)의 혼합, 기공, 결정립의 신장과 정렬, 결정립 크기 분포의 균일도와 공간적 불균일성이 경도에 들어간다.

<p align="center"><img src="docs/images/dataset_samples.png" alt="train 이미지 예시 8장" width="900"><br><sub>train 이미지 예시. 윗줄은 경계가 선명한 이미지로 결정립 크기, 어두운 상, 기공이 이미지마다 다르다. 아랫줄은 신장·정렬된 구조와 화질이 나쁜 경우다. 오른쪽 아래처럼 노이즈가 심하면 결정립 경계가 보이지 않는다.</sub></p>

## 2. 해결한 문제

| 문제 | 왜 어려운가 | 답 | 상세 |
|---|---|---|---|
| 정답이 있는 이미지가 500장뿐이다 | 이미지에서 경도를 바로 맞히는 큰 모델은 500장을 외운다 | 재료 요인을 직접 재는 특징, 고정 임베딩, 짧게 미세조정한 CNN을 같은 5-fold에서 비교하고 음수가 아닌 가중치로 섞었다 | [5.1](#51-미세구조-특징), [5.5](#55-블렌드와-nested-cv) |
| 화질이 이미지마다 다르고 약 40%는 결정립 경계가 보이지 않는다 | 경계를 찾아야 결정립 크기를 재는데 노이즈가 경계를 지운다. 제곱오차의 절반 이상이 이런 이미지에서 나왔다 | 화질 지표 두 개로 이미지를 세 무리로 나누고 무리마다 다른 보정을 쓴다 | [3.1](#31-예측-파이프라인) |
| 평균 결정립 크기로는 잡히지 않는 요인이 있다 | 공식 자료가 말한 "크기 분포의 균일도"와 "공간적 불균일성"은 이미지 전체 평균에 드러나지 않는다 | 이미지를 4×4 블록으로 나눠 블록별 결정립 크기의 표준편차(het4)를 쟀다 | [5.2](#52-블록별-결정립-크기-불균일도-het4) |
| 노이즈 이미지에서는 het4를 잴 수 없다 | 블록 자기상관, 블록 스펙트럼, 영역 분할, 격자 CNN이 모두 실패했다 | 깨끗한 train 이미지를 노이즈 이미지처럼 열화시키고, 원본에서 잰 값을 정답으로 판독기 CNN을 학습했다. 경도 정답과 test 이미지는 쓰지 않는다 | [5.3](#53-het-판독기) |
| 제출은 하루 5번, public은 300장이다 | Public에 숫자를 맞추면 잡음에 맞추게 되고, CV만 보면 이미지 몇 장에 몰린 개선에 속는다 | 사전 등록, nested CV, 안전·과감 판정, 강도만 바꾸는 파일 차단, public 점수 예측 모델 | [4.3](#43-제출-파일-판정), [5.8](#58-public-점수-예측-모델) |
| GPU가 노트북 한 대뿐이다 | 클라우드 작업 환경에는 GPU가 없고, 노트북은 다른 프로젝트와 나눠 썼다 | 학습 계획을 번호 붙인 섹션으로 쓰고, 노트북은 결과를 텍스트로 돌려보낸다 | [3.3](#33-실행-환경), [4.4](#44-gpu-학습-한-섹션) |
| 저장소가 공개다 | test 예측이나 정답 사본이 올라가면 대회 규칙을 어긴다 | 올리지 않을 파일을 `.gitignore`로 막고, 이미 올라간 파일은 히스토리에서 지웠다 | [7장](#7-문제-해결-사례), [부록](#부록-대회-규칙-준수) |

## 3. 시스템 구성

### 3.1 예측 파이프라인

최종 파일 `blend_v40b8a4`는 모든 이미지에 기본 블렌드를 적용한 뒤, 화질에 따라 나눈 세 무리에 서로 다른 보정을 더한다.

```mermaid
flowchart TD
    A["이미지 256×256<br/>train 500 / test 1,000"] --> Q["화질 판정<br/>노이즈 추정값, 경계선 신호 대 잡음비"]
    A --> B["기본 블렌드 v21base<br/>특징 GBM·ridge + 임베딩 헤드 + CNN<br/>NNLS, 미세·노이즈 셀은 CNN 비중 0.8"]
    Q -->|"깨끗함<br/>train 267 / test 519"| C["결정립 분할<br/>het4 보정 (분할 6종 평균)<br/>물리 회귀식과 반반"]
    Q -->|"중간 노이즈, 경계선 보임<br/>train 21 / test 42"| M["물리 회귀식 formula7<br/>혼합 비율 0.5"]
    Q -->|"노이즈 심함 G1<br/>train 208 / test 433"| R["het 판독기 CNN 6개<br/>B8f: B5 Noisy Student, 3시드<br/>AP4f: B4 AdvProp, 3시드"]
    R --> O["보정항 β·(het − g(logN))<br/>기울기 조정 0.75"]
    B --> F["v30b 규칙으로 합침"]
    C --> F
    M --> F
    O --> F
    F --> Z["blend_v40b8a4"]
```

<p align="center"><img src="docs/images/quality_groups.png" alt="노이즈 분포와 세 무리" width="900"><br><sub>train 500장의 화질. 왼쪽은 추정 노이즈 표준편차의 분포, 오른쪽은 노이즈와 경계선 신호 대 잡음비로 본 세 무리다. 노이즈 9.5 미만이면 깨끗한 이미지, 9.5 이상이면서 경계선 비가 0.5 미만이면 G1이다.</sub></p>

| 모듈 | 하는 일 | 코드 |
|---|---|---|
| 미세구조 특징 | 결정립, 어두운 상, 기공, 신장과 정렬, 화질 지표를 이미지마다 계산 | [src/features.py](src/features.py) |
| 특징 모델 | 특징 표로 LightGBM, CatBoost, ridge, SVR 학습 | [src/train_gbm.py](src/train_gbm.py) |
| 임베딩 헤드 | 사전학습 백본의 고정 임베딩에 ridge, KRR, SVR 헤드 | [src/extract_embeddings.py](src/extract_embeddings.py), [src/train_head.py](src/train_head.py) |
| CNN 미세조정 | 열화 증강과 TTA를 쓴 이미지 회귀 | [src/train_cnn.py](src/train_cnn.py) |
| 블렌드 | OOF로 NNLS 가중치 적합, nested CV, 셀별 CNN 비중 | [src/ensemble.py](src/ensemble.py), [src/blend_cells.py](src/blend_cells.py) |
| het4 | 4×4 블록별 결정립 크기와 유효 결정립 수 | [src/het_blocks.py](src/het_blocks.py), [src/het_offset.py](src/het_offset.py) |
| het 판독기 | 노이즈 이미지에서 블록별 het와 결정립 수를 읽는 CNN | [src/het_cnn.py](src/het_cnn.py), [tools/fsim/het_fsim.py](tools/fsim/het_fsim.py) |
| 열화 시뮬레이터 | 깨끗한 이미지를 장면 요소로 분해해 노이즈 이미지처럼 다시 그림 | [tools/fsim/fx_sim.py](tools/fsim/fx_sim.py), [tools/fsim/degrade_sim.py](tools/fsim/degrade_sim.py) |
| 복원 모델 | 잡음 제거, 흐림 복원, 대비 복원 U-Net | [src/restore.py](src/restore.py) |
| 제출 판정 | 사전 등록 검증, public 점수 예측, 슬롯 판정 | [pipeline/d1016/pub/](pipeline/d1016/pub), [pipeline/d1018/judge_slots1018.py](pipeline/d1018/judge_slots1018.py) |
| 최종 빌드 | v30b 위에서 G1 행의 판독기를 바꿔 얹음 | [pipeline/d1018/g1mix11/build_g1mix11.py](pipeline/d1018/g1mix11/build_g1mix11.py) |

### 3.2 작업 구조

작업을 다섯 역할로 나눠 병렬로 돌렸다. 역할마다 맡은 파일이 정해져 있고, 공용 코드(`src/common.py`, `src/folds.py`)는 메인 세션만 고친다. 규약은 [CLAUDE.md](CLAUDE.md)에, 역할별 지침은 [.claude/agents/](.claude/agents)에 있다.

```mermaid
flowchart LR
    U["나<br/>목표, 제출 선택, GPU 배분"] --> M["메인 세션<br/>실험 배정, 점수 취합, 판정"]
    M --> E1["eda-analyst<br/>데이터 분석"]
    M --> E2["feature-engineer<br/>특징 + GBM"]
    M --> E3["embedding-modeler<br/>임베딩 + 헤드"]
    M --> E4["cnn-trainer<br/>CNN, 판독기"]
    E2 --> X["experiments/이름/<br/>oof.csv, score.json"]
    E3 --> X
    E4 --> X
    E1 -->|"분석 노트"| M
    X --> L["LEADERBOARD.md"]
    X --> E5["ensembler<br/>NNLS, nested CV"]
    E5 --> S["제출 후보와 판정 결과"]
    S --> U
```

| 역할 | 맡은 일 | 진입점 |
|---|---|---|
| eda-analyst | 정답과 특징 분석, 누수와 분포 점검 | [experiments/eda/NOTES.md](experiments/eda/NOTES.md) |
| feature-engineer | 수작업 미세구조 특징과 GBM | `src/features.py`, `src/train_gbm.py` |
| embedding-modeler | 고정 사전학습 백본과 헤드 | `src/extract_embeddings.py`, `src/train_head.py` |
| cnn-trainer | CNN 미세조정, 복원 모델, het 판독기 | `src/train_cnn.py`, `src/restore.py`, `src/het_cnn.py` |
| ensembler | OOF 블렌드, 제출 파일 | `src/ensemble.py` |

### 3.3 실행 환경

| 환경 | 사양 | 한 일 |
|---|---|---|
| 클라우드 작업 환경 | CPU 4코어, GPU 없음. GitHub와 PyPI에는 접속되고 Hugging Face는 막혀 있다 | 특징 계산, 헤드와 GBM 학습, 블렌드, 검증, 제출 판정, 열화 시뮬레이터 보정 |
| 노트북 | RTX 5060 8GB 한 대. 10-11 저녁까지는 다른 프로젝트와 나눠 썼다 | CNN 미세조정, 복원 모델, het 판독기 학습(섹션 1 ~ 28) |

두 환경은 git 브랜치와 텍스트 메시지로 이어진다. 노트북 세션은 코드를 pull해서 학습만 하고 commit이나 push를 하지 않는다. 결과는 ID 순서로 정렬한 텍스트로 클라우드 세션에 보내고, 클라우드 쪽에서 ID와 합계를 확인한 뒤 파일로 되살린다([pipeline/ingest.py](pipeline/ingest.py), `src/het_cnn.py --dump / --ingest`).

## 4. 동작 흐름

### 4.1 이미지 한 장의 예측

1. 이미지의 노이즈 표준편차와 경계선 신호 대 잡음비를 추정한다. 둘 다 이미지 한 장에서 계산하는 값이라 test 이미지에도 쓸 수 있다.
2. 특징 모델, 임베딩 헤드, CNN의 예측을 NNLS 가중치로 섞는다. 결정립이 미세하고 노이즈가 큰 셀에서는 CNN 비중을 0.8로 올린다.
3. 깨끗한 이미지면 결정립을 분할해 het4와 유효 결정립 수를 재고 보정항을 더한 뒤, 물리 회귀식의 예측과 반반 섞는다.
4. 노이즈가 중간이고 경계선이 보이는 이미지면 같은 회귀식을 0.5 비율로 섞는다.
5. G1 이미지면 판독기 6개가 읽은 het와 결정립 수를 계열별로 평균해, 결정립 수로 설명되지 않는 het 성분만 보정항으로 더한다.

### 4.2 실험 한 건

1. `python -m src.folds`가 만든 공통 5-fold([data/folds.csv](data/folds.csv), 정답 구간 층화, seed 42)를 읽는다.
2. 모델을 fold마다 학습하고 `experiments/<이름>/oof.csv`(train 500장의 fold 밖 예측)와 `score.json`(CV RMSE, fold별 RMSE)을 남긴다.
3. [experiments/LEADERBOARD.md](experiments/LEADERBOARD.md)에 한 줄을 더한다.
4. `python -m src.ensemble`이 OOF만으로 가중치를 구하고 nested CV 점수를 낸다.

test 예측(`test.csv`)은 같은 폴더에 만들어지지만 `.gitignore`로 막아 저장소에 올리지 않는다.

### 4.3 제출 파일 판정

```mermaid
flowchart TD
    I["새 아이디어"] --> P["후보 목록과 통과 기준을 파일로 고정<br/>PREREG.txt + sha256"]
    P --> N["nested CV로 점수 계산"]
    N --> K{"강도만 바꾸는 변경인가"}
    K -->|"예"| X["제출하지 않음"]
    K -->|"아니오"| S{"안전 조건 4가지를 모두 통과하는가"}
    S -->|"예"| SAFE["안전 슬롯"]
    S -->|"아니오"| B{"CV 손실이 RMSE 0.02 이하이고<br/>public에서 크게 움직일 변화인가"}
    B -->|"아니오"| X
    B -->|"예"| G["public 점수 예측 모델로<br/>현재 최고점을 이길 확률 계산"]
    G --> BOLD["과감 슬롯, 확률이 높은 순"]
    SAFE --> D["내가 그날 낼 파일을 고름"]
    BOLD --> D
    D --> R["제출, public 점수 기록"]
    R --> G
```

안전 조건은 네 가지다. Nested CV가 좋아질 것, 5개 fold 중 3개 이상에서 좋아질 것, fold를 40번 다시 나눠도 평균이 좋아질 것, 개선 폭이 가장 큰 이미지 3장을 빼도 좋아질 것. 하루 5회 가운데 1~2개를 안전 파일에, 나머지를 과감한 파일에 썼다.

### 4.4 GPU 학습 한 섹션

```mermaid
sequenceDiagram
    participant U as 나
    participant C as 클라우드 세션
    participant L as 노트북 세션 (GPU)
    C->>C: 계획서에 섹션 N 작성 (명령, 통과 기준)
    U->>L: "섹션N 실행"
    L->>L: git pull, 시드 단위로 학습
    L->>C: 결과를 텍스트로 전송 (dump)
    C->>C: ID와 합계 확인 후 복원 (ingest)
    C->>C: 사전 등록한 기준으로 판정
    C->>U: 제출 후보와 판정 결과
```

계획서는 [notes/handoff/laptop-gpu.md](notes/handoff/laptop-gpu.md)다. 섹션 1 ~ 28을 여기에 쌓았고 마지막 섹션 28은 마감 9시간 전인 10-19 00:36에 시작했다.

## 5. 핵심 기술

### 5.1 미세구조 특징

경계가 보이는 이미지에서는 결정립을 직접 분할한다. 가우시안으로 평활하고 Sato 필터로 경계선 응답을 얻은 뒤, 응답이 낮은 곳을 결정립 내부 씨앗으로 삼아 watershed를 돌린다. 분할한 결정립은 조명을 보정한 밝기와 면적으로 기지, 어두운 상, 기공으로 나누고 가장자리에 잘린 것을 따로 표시한다. 여기서 결정립 수와 크기, 어두운 상 분율, 기공 분율, 종횡비와 정렬도 같은 값을 뽑는다([src/features.py](src/features.py), [src/het_blocks.py](src/het_blocks.py)의 `segment`, `grain_table`).

<p align="center"><img src="docs/images/segmentation_steps.png" alt="결정립 분할 단계" width="820"><br><sub>깨끗한 train 이미지 한 장의 분할 과정. 원본, 평활, 경계선 응답, 씨앗, watershed 분할, 결정립 분류 순서다.</sub></p>

모든 특징은 이미지 한 장 안에서만 계산한다. 이미지 사이에서 맞추는 값이 없어서 test 이미지에 적용해도 규칙에 걸리지 않는다.

### 5.2 블록별 결정립 크기 불균일도 het4

이미지를 원점에 맞춘 4×4 격자(64px 블록 16개)로 나누고 블록마다 결정립 크기 값을 잰다. 블록 값은 기공이 아닌 픽셀마다 그 픽셀이 속한 결정립의 면적 a로 a^(-1/2)를 구해 평균하고 -2·log를 취한 값이다. 16개 블록 값의 표준편차가 het4다. 유효 결정립 수 N_eff는 안쪽 결정립 수에 가장자리 결정립 수의 절반을 더한다([src/het_blocks.py](src/het_blocks.py)).

<p align="center"><img src="docs/images/het4_example.png" alt="결정립 수가 같고 het4가 다른 두 이미지" width="820"><br><sub>결정립 수(약 200개)가 같아 평균 크기는 비슷하지만 오른쪽 이미지는 블록마다 결정립 크기가 크게 다르다(het4 0.31과 0.11). 전체 평균만 보는 특징은 두 이미지를 구분하지 못한다.</sub></p>

보정은 기본 블렌드의 nested OOF 잔차를 [1, het4, N_eff^0.25]에 OLS로 회귀한 것이다([src/het_offset.py](src/het_offset.py)). 노이즈 9.5 미만인 이미지에만 적용했고, 이 한 번의 변경으로 public이 11.7304에서 11.0751로 내려갔다. 대회 전체에서 단일 변경으로는 가장 큰 폭이다. 10-11에는 분할 방법 6가지로 het4를 다시 재서 평균해 측정 잡음을 줄였다.

### 5.3 het 판독기

G1 이미지에서는 경계가 보이지 않아 het4를 잴 수 없다. 그래서 이미지에서 블록별 값 16개와 log N_eff를 읽는 CNN을 학습했다([src/het_cnn.py](src/het_cnn.py)).

- 학습에는 깨끗한 train 이미지 267장만 쓴다. 매번 노이즈 이미지처럼 다시 그린 사본이 입력이고, 깨끗한 원본에서 잰 블록 값과 결정립 수가 정답이다.
- 경도 정답은 읽지 않는다. test 이미지는 학습이 끝난 모델을 통과시키는 데만 쓴다.
- 출력은 격자에 정렬된 FPN 헤드에서 나온다. 손실은 블록 값, het, log N, 이미지 안 편차, 셀 값의 다섯 항이다.
- 증강으로 라벨 맵을 확대하는 zoom과 두 이미지를 합성하는 mosaic을 쓰고, 예측은 D4 여덟 방향을 평균한다.

<p align="center"><img src="docs/images/reader_training.png" alt="판독기 학습 데이터" width="820"><br><sub>판독기 학습 데이터. 깨끗한 train 이미지(1)에서 정답을 재고, 같은 이미지를 열화시킨 사본(2)을 입력으로 쓴다. 학습된 판독기가 실제 노이즈 이미지(3)를 읽는다.</sub></p>

사본을 만드는 열화 시뮬레이터는 깨끗한 이미지를 장면 요소로 분해한다. watershed 라벨 맵, 조명 곡면 위의 결정립별 밝기, 경계선 띠와 선의 깊이, 기공 마스크로 나눈 다음, 어두운 상의 대비를 낮추고 선을 옅게 하고 흐림과 백색 잡음을 더해 다시 그린다([tools/fsim/fx_sim.py](tools/fsim/fx_sim.py)). 파라미터의 사전 분포는 실제 train 이미지의 통계에만 맞췄다. 이미지 통계 약 70개를 맞추는 ABC, 모멘트 맞춤, 실제와 모사를 가르는 분류기를 속이는 방향의 베이지안 최적화를 차례로 썼다([tools/fsim/degrade_sim.py](tools/fsim/degrade_sim.py)).

<p align="center"><img src="docs/images/scene_decomposition.png" alt="장면 분해" width="820"><br><sub>열화 시뮬레이터가 깨끗한 이미지에서 남기는 것. 결정립별 밝기와 조명 곡면, 경계선 깊이, 기공으로 분해한 뒤 잡음 없이 다시 그리고(5), 잡음을 더한다(6).</sub></p>

<p align="center"><img src="docs/images/degrade_ladder.png" alt="노이즈 수준별 열화 사본과 실제 이미지" width="900"><br><sub>윗줄은 깨끗한 train 이미지 한 장을 노이즈 수준을 올려 가며 열화시킨 사본, 아랫줄은 비슷한 노이즈 수준의 실제 train 이미지다.</sub></p>

학습 레시피는 두 가지를 썼다. A3는 `src/het_cnn.py`의 렌더만 쓰고, B1은 렌더의 절반을 위 시뮬레이터의 사본으로 바꾼다([tools/fsim/het_fsim.py](tools/fsim/het_fsim.py)). 최종 파일에는 계열 두 개가 들어갔다. B8f는 EfficientNet-B5 Noisy Student에 B1 레시피, AP4f는 EfficientNet-B4 AdvProp에 A3 레시피이고 각각 3시드다.

<table>
<tr>
<td width="55%"><img src="docs/images/reader_heldout.png" alt="판독기와 측정값 비교"></td>
<td width="45%"><img src="docs/images/training_curves.png" alt="학습 곡선"></td>
</tr>
<tr>
<td><sub>학습에 쓰지 않은 fold의 깨끗한 train 이미지를 열화시켜 읽은 값과 원본에서 잰 값. het4의 상관은 두 계열 모두 0.94, log N은 0.98이다.</sub></td>
<td><sub>왼쪽은 B5 Noisy Student 판독기의 손실 항별 학습 곡선, 오른쪽은 EfficientNetV2-S CNN의 fold별 검증 RMSE다.</sub></td>
</tr>
</table>

보정항은 β·(het − g(logN))이다. 판독기가 읽은 het에서 결정립 수로 설명되는 부분 g(logN)을 빼고 남은 성분에만 기울기를 준다. 후보 18개를 미리 선언하고 nested CV 안에서 고르게 했으며(v30b), 기울기 조정 0.75도 그 안에서 정해졌다.

### 5.4 물리 회귀식 formula7

깨끗한 이미지에는 공식 자료의 요인을 그대로 옮긴 7항 선형 회귀식을 기본 블렌드와 반반 섞었다. 항은 어두운 상 분율, 기공 분율, 종횡비, 정렬도, log N_eff, het4, 가장자리에 잘린 결정립 비율이다. 이 한 번으로 public이 10.5130에서 10.2394로 내려갔다(v25). 노이즈가 중간이지만 경계선이 보이는 이미지(train 21장, test 42장)에도 같은 식을 0.5 비율로 썼다(v26L). 코드는 [pipeline/d1009/J/](pipeline/d1009/J)와 [pipeline/d1010/L/](pipeline/d1010/L)에 있다.

### 5.5 블렌드와 nested CV

기본 실험은 세 계열 71건이다. 계열별로 가장 낮은 CV RMSE는 수작업 특징 12.21, 임베딩 헤드 12.56, CNN 12.26이었다.

<p align="center"><img src="docs/images/experiment_cv.png" alt="기본 실험의 CV RMSE" width="820"><br><sub>기본 실험 71건의 CV RMSE. 모든 실험이 같은 5-fold를 쓴다. 세로선은 계열별 최저값이다.</sub></p>

블렌드 가중치는 OOF 예측에 NNLS로 맞춘다([src/ensemble.py](src/ensemble.py)). 점수는 nested CV로 매긴다. 바깥 fold 하나를 빼고 나머지 네 fold에서 가중치와 후보 선택을 다시 한 뒤 빠진 fold를 예측하는 방식이라, 선택 과정에서 생기는 낙관 편향이 점수에 들어간다.

CNN은 결정립이 미세하고 노이즈가 큰 이미지에서만 특징 모델보다 나았다. 그 셀에서만 CNN 비중을 높이는 셀별 블렌드를 따로 만들었다([src/blend_cells.py](src/blend_cells.py)).

<p align="center"><img src="docs/images/group_error.png" alt="화질 무리별 OOF RMSE" width="760"><br><sub>계열별로 CV가 가장 낮은 실험의 OOF RMSE를 화질 무리별로 나눈 것. 깨끗한 이미지에서는 세 계열이 비슷하고, G1에서는 CNN이 가장 낮다.</sub></p>

### 5.6 CNN 미세조정

[src/train_cnn.py](src/train_cnn.py)의 설정은 500장에서 CV를 정직하게 유지하는 쪽으로 잡았다.

- epoch 수를 고정하고 마지막 가중치로 검증 fold를 예측한다. 검증 점수로 체크포인트를 고르지 않는다.
- 크기를 바꾸지 않는 무작위 자르기를 쓴다. 결정립과 기공의 크기가 그대로 남는다.
- 입력은 원본과 NLM 잡음 제거본 두 채널이다.
- train의 깨끗한 절반은 일정 확률로 자신의 열화 사본으로 바뀐다(같은 정답). 사본의 예측은 같은 증강을 준 원본의 예측 쪽으로 끌어당긴다.
- 추론은 256×256 전체에 D4 TTA를 쓴다.

### 5.7 복원 모델

노이즈를 걷어내면 측정이 나아질 것이라 보고 작은 U-Net을 만들었다([src/restore.py](src/restore.py)). 가장 깨끗한 train 이미지를 열화시킨 쌍으로 학습했고 정답과 test 이미지는 쓰지 않았다. 검증 PSNR은 중간 노이즈에서 26.6에서 30.6으로, 높은 노이즈에서 22.0에서 28.1로 올랐다.

<p align="center"><img src="docs/images/restore_before_after.png" alt="복원 전후" width="900"><br><sub>노이즈 수준이 다른 train 이미지 다섯 장과 복원 결과. 잡음은 줄지만 입력에서 이미 사라진 결정립 경계는 돌아오지 않는다.</sub></p>

복원 이미지에서 다시 뽑은 특징은 public을 0.045 낮췄다(v7). 복원 이미지의 임베딩과 GBM은 효과가 없었다([7장](#7-문제-해결-사례)).

### 5.8 Public 점수 예측 모델

지금까지 낸 파일의 public 점수와 파일 사이의 예측 차이로, 새 파일이 public MSE를 얼마나 바꿀지와 그 불확실성을 추정하는 kriging 모델이다([pipeline/d1016/pub/](pipeline/d1016/pub)). 제출할 때마다 점수를 더해 31번까지 갱신했다. 이 값으로 "현재 최고점을 이길 확률"을 계산해 과감한 슬롯의 순서를 정했다. 파일을 고르는 데만 썼고 가중치나 강도를 맞추는 데는 쓰지 않았다. 정답이나 test 이미지로 학습하는 부분은 없다.

## 6. 주요 설계 결정

| 결정 | 버린 대안 | 얻은 것 | 치른 대가 |
|---|---|---|---|
| 모든 모델이 같은 5-fold와 같은 결과물 형식(`oof.csv`, `score.json`)을 쓴다 | 모델마다 편한 검증 방식 | 실험 71건을 한 표에서 비교하고 OOF로 바로 섞는다 | fold 구성에 따른 흔들림은 40회 재분할 검사로 따로 본다 |
| 블렌드 점수는 nested CV로 매긴다 | OOF 전체에 맞춘 가중치의 점수를 그대로 쓰기 | 선택 편향이 점수에 들어간다. 최종 nested OOF 10.44, test 전체 환산 10.42 | 계산이 길어지고, 후보를 늘리면 점수가 그만큼 나빠진다 |
| 새 아이디어는 후보와 통과 기준을 결과를 보기 전에 파일로 고정한다 | 결과를 보고 후보 고르기 | 사후에 고른 항이 통과하는 일을 막는다 | 기준에 조금 못 미친 아이디어도 버린다 |
| 화질로 이미지를 세 무리로 나눠 무리마다 다른 보정을 쓴다 | 전체 이미지에 한 가지 보정 | 잴 수 있는 곳은 직접 재고, 못 재는 곳에만 판독기를 쓴다 | 경계 근처 이미지의 규칙이 복잡해진다 |
| 노이즈 이미지는 구조 측정값을 읽는 판독기로 다룬다 | 이미지에서 경도를 바로 맞히는 CNN | 경도 정답을 쓰지 않아 500장에 과적합할 위험이 작고, 학습 사본을 얼마든지 만든다 | 열화 사본이 실제 노이즈 이미지와 닮아야 해서 시뮬레이터 보정에 시간이 든다 |
| 판독기는 레시피가 다른 계열의 평균으로만 낸다 | 시드만 다른 파일을 나란히 제출 | 기대 차이가 0인 파일을 public으로 고르는 일이 없다 | 낼 수 있는 후보가 줄어든다 |
| Public 점수는 어떤 변화를 넣을지 고르는 데만 쓴다 | 배율과 가중치를 public에 맞추기 | Private 점수가 CV 근처에 머문다 | Public 순위에서는 손해를 볼 수 있다 |
| CNN은 고정 epoch의 마지막 가중치로 예측한다 | 검증 점수가 가장 좋은 체크포인트 고르기 | CV가 체크포인트 선택으로 낙관적이 되지 않는다 | 마지막 epoch의 흔들림을 그대로 안는다. 시드 평균으로 줄인다 |
| 공개 저장소에 test 예측, 정답 사본, 가중치, 대회 이미지를 올리지 않는다 | 비공개 저장소 | 작업 과정을 그대로 공개한다 | 재현하려면 데이터와 캐시를 직접 만들어야 한다 |
| 최종 파일을 만든 스크립트를 고치지 않고 `pipeline/`에 복사한다 | 실행되는 패키지로 다시 정리 | 스크립트끼리 하는 sha256 확인이 그대로 유효하다 | 절대 경로 때문에 원래 환경 밖에서는 그대로 돌지 않는다 |
| GPU 결과는 텍스트로 받아 확인한 뒤 복원한다 | 노트북에서 commit과 push | 노트북 세션이 공개 저장소에 test 예측을 올릴 길이 없다 | 큰 출력은 조각으로 나눠 보내야 한다 |

## 7. 문제 해결 사례

| 증상 | 근본 원인 | 조치 |
|---|---|---|
| 노이즈가 가장 심한 1/3 이미지에 별도 기울기를 준 ridge(v12)가 nested CV를 5개 fold 모두에서 낮췄는데(12.41에서 12.16), public은 11.7997에서 11.9094로 나빠졌다 | CV 개선이 train 이미지 몇 장에 몰려 있었다 | 제출 판정에 "개선 폭이 큰 이미지 3장을 빼도 좋아지는가"와 "fold를 40번 다시 나눠도 좋아지는가"를 넣었다 |
| 보정항을 1.5배로 키운 파일(v23m15)의 점수로 public이 원하는 배율을 거꾸로 계산하니 1.3이 나왔다. Train에서 구한 최적값은 0.9였다 | 이 보정이 걸리는 이미지는 public 300장 중 약 34장뿐이다. 그 표본에서 읽은 배율은 잡음에 가깝다 | 배율과 가중치를 public에 맞추는 일을 그만뒀다. CNN 비중을 public 추세로 정했던 v14 방식도 다시 쓰지 않았다 |
| 판독기 보정 계수를 0.7배로 줄인 v31s는 CV 판정을 통과했는데, public은 10.0207에서 10.1953으로 나빠졌다(public MSE +3.5) | 강도만 바꾸는 변경은 train에서의 근거가 작고, public 300장에서는 크게 흔들린다 | 강도만 바꾸는 파일은 판정 단계에서 막았다. 이후에는 구조가 바뀌는 변경만 냈다 |
| het4 보정이 깨끗한 이미지에서 크게 먹혔지만 나머지 40%에는 적용할 수 없었다 | 분할이 경계선에 기대는데 노이즈가 경계선을 지운다. 블록 자기상관, 블록 스펙트럼, 영역 분할, 격자 CNN으로 바꿔 봐도 값이 나오지 않았다 | 깨끗한 이미지를 열화시킨 사본으로 판독기 CNN을 학습했다([5.3](#53-het-판독기)). 블록 단위로 정밀하게 만든 국소화 버전이 사전 등록 기준을 넘은 뒤 G1 전체에 적용했다(v24, 10.5130) |
| 복원 모델의 PSNR은 올랐는데 복원 이미지의 임베딩과 GBM은 블렌드에 보탬이 되지 않았다 | 복원은 잡음을 줄일 뿐이다. 입력에서 사라진 경계와 어두운 상의 대비는 만들어 내지 못한다 | 복원 이미지에서 다시 뽑은 특징만 남겼다(v7, public -0.045). 이후 노이즈 이미지는 판독기로 다뤘다 |
| 10-06에 저장소를 공개하기로 한 뒤 보니 초기 실험의 `test.csv` 16개와 train 정답 사본이 커밋에 들어 있었다 | 공개하기 전에는 실험 폴더의 test 예측도 함께 커밋하고 있었다 | 브랜치 히스토리를 다시 써서 모든 커밋에서 해당 파일을 지웠다. `.gitignore`에 test 예측, 가중치, 대회 이미지가 담긴 그림을 넣고 test 예측은 작업 캐시에만 보관했다 |
| 클라우드 작업 환경에서는 timm의 기본 경로로 사전학습 가중치를 받을 수 없었다 | 이 환경은 huggingface.co에 접속하지 못한다. github.com은 열려 있다 | GitHub 릴리스에 가중치가 있는 모델이면 그 주소를 먼저 쓰는 `create_timm`을 만들었다([src/common.py](src/common.py)) |
| 3시드 학습을 한 번의 명령으로 돌리다 끊기면 마지막 fold들이 비어 블렌드에 넣을 수 없었다 | `train_cnn`이 fold를 바깥 루프로, 시드를 안쪽 루프로 돈다 | 시드 하나씩 따로 실행해 fold-시드 단위로 캐시에 남기고, 5개 fold가 모두 끝난 시드만 모아 조립하도록 계획서를 고쳤다 |
| 10-06 오전 분석이 잔차 분산이 결정립 수 N에 반비례한다는 점을 들어, 깨끗한 이미지의 오차를 정답 잡음의 바닥으로 봤다 | 계수를 같은 잔차에 맞췄으니 바닥과 잔차가 같게 나오는 것이 당연했다. 이 방법으로는 정답 잡음과 1/N로 커지는 모델 오차를 가를 수 없다 | 같은 날 오후에 결론을 거두고 "정답 잡음의 상한"으로 고쳐 적었다([experiments/eda/NOTES.md](experiments/eda/NOTES.md)). 이틀 뒤 het4가 깨끗한 이미지의 오차를 크게 줄였다 |

GPU를 다른 프로젝트와 나눠 쓰던 기간에는 한쪽 작업이 끝나면 GPU를 넘기는 인계 절차를 계획서에 넣어 운영했다.

## 8. 검증 결과

### 8.1 최종 결과

| 항목 | 결과 |
|---|---|
| 최종 제출 파일 | `blend_v40b8a4` (public 최고점 파일이 마감 시각에 자동으로 선택됨) |
| Public RMSE | 9.9433 (9.9433362872) |
| Private RMSE | 10.6187 (10.6186914819) |
| 최종 석차 | 30위 / 414팀 |
| 목표 | Public 10 이하. 10-15에 9.9868로 처음 넘었고 최종은 9.9433 |
| 첫 제출 대비 | 12.3454에서 9.9433으로 2.40 낮춤 |

<p align="center"><img src="docs/images/leaderboard_final.png" alt="최종 리더보드" width="760"><br><sub>대회가 끝난 뒤의 리더보드 화면. 맨 위 고정 줄이 내 순위(#30, 9.9433)이고 그 아래는 1~10위다.</sub></p>

진행 중에 9 이하와 8점대를 추가 목표로 올려 잡았지만 닿지 못했다.

### 8.2 점수가 내려간 순서

| 날짜 | 파일 | 변경 | Public |
|---|---|---|---|
| 10-06 | v2 | 첫 블렌드 (특징, 임베딩, CNN) | 12.3454 |
| 10-06 | v10 | 공간 불균일 특징, 복원 이미지 특징, 노트북 GPU CNN | 11.8267 |
| 10-07 | v17 | 미세·노이즈 셀에서 CNN 비중을 높인 셀별 블렌드 | 11.7285 |
| 10-08 | v19 | 깨끗한 이미지에 het4 보정 | 11.0751 |
| 10-08 | v22 | 노이즈 이미지에 het 판독기 보정 | 10.9742 |
| 10-09 | v24 | 국소화 판독기를 G1 전체에 | 10.5130 |
| 10-09 | v25 | 깨끗한 이미지에 formula7 | 10.2394 |
| 10-10 | v28n | 중간 노이즈 이미지에 formula7, G1 기울기 조정 | 10.0712 |
| 10-11 | v30b | 분할 6종 평균 het4, nested CV 안에서 고른 판독기 | 10.0207 |
| 10-15 | v33xb | 레시피가 다른 판독기 두 개의 평균 | 9.9868 |
| 10-19 | v40b8a4 | B5 Noisy Student와 B4 AdvProp 판독기 | 9.9433 |

제출 51회 전체는 [docs/development-log.md](docs/development-log.md#전체-제출-기록-51회)와 [docs/data/submissions.csv](docs/data/submissions.csv)에 있다.

### 8.3 CV와 Public

<p align="center"><img src="docs/images/cv_vs_public.png" alt="nested CV와 public RMSE" width="560"><br><sub>제출 51회의 nested CV와 public RMSE. 색은 제출 순서다. Public은 줄곧 CV보다 0.55~0.95 낮았다. 빨간 테두리 두 점은 CV 판정과 public이 어긋난 v12와 v31s다.</sub></p>

Public이 CV보다 일관되게 낮았기 때문에 CV의 절대값 대신 파일 사이의 차이로 판단했다.

### 8.4 Public과 Private

| 기준 | RMSE |
|---|---|
| Public (300장) | 9.9433 |
| Private (700장) | 10.6187 |
| test 1,000장 전체 (MSE 가중 환산) | 10.4207 |
| Nested OOF (train 500장) | 10.4395 |

Private은 public보다 0.675 높았고 nested OOF보다는 0.179 높았다. Public과 private을 합친 test 전체로 환산하면 10.42로 CV(10.44)와 거의 같다. Public 300장이 상대적으로 쉬운 표본이었다고 본다. 10-10 점검에서 나온 "우리 public 점수는 운이 2 표준편차쯤 좋은 쪽"이라는 추정과도 맞는다.

Public 점수 51개로 어떤 조각을 넣을지 골랐으므로, 가중치를 맞추지 않았어도 public 표본 쪽으로 약한 선택 편향이 남았을 수 있다(추정).

### 8.5 남은 오차

- G1 이미지가 전체 제곱오차의 53%를 차지했다. 이 이미지들의 남은 오차는 대부분 어두운 상 분율에서 나오는데, 노이즈가 그 정보를 지워서 잴 방법을 찾지 못했다.
- 남은 제곱오차의 66%가 "이미지 속 결정립 수가 적을수록 커지는" 1/N 경향을 따랐다. 이 항이 정답 쪽 잡음인지 모델 오차인지는 가르지 못했다([7장](#7-문제-해결-사례)).
- 상위권과의 차이(public MSE 약 14)는 결정립 수가 적은 이미지에서 나는 것으로 추정했다. 8점대에는 public MSE를 15 이상 줄이는 단일 레버가 필요했고, 그런 레버가 남아 있을 확률을 0.2% 정도로 봤다. 그 뒤로는 검증된 조각을 쌓는 데 GPU를 썼다.

### 8.6 효과가 없었던 시도

| 시기 | 시도 | 결과 |
|---|---|---|
| 10-05 ~ 10-07 | 전역 히스토그램과 텍스처, 결정립별 집계, 경계 대비, 어두운 상 배치, kNN 잔차, ID 순서, PNG 메타데이터, 근접 중복 | 효과 없음 |
| 10-07 | 복원 이미지 임베딩과 GBM, ConvNeXt-tiny, 다중 스케일 상 분율, 노이즈 구간별 블렌드 가중치 | 효과 없음 |
| 10-07 | 노이즈 상위 1/3 별도 기울기 (v12) | CV 개선, public 악화 |
| 10-07 ~ 10-08 | 노이즈 이미지 het: 격자 CNN, 블록 자기상관과 스펙트럼, 영역 분할 | 효과 없음 |
| 10-08 ~ 10-09 | 렌더로 학습한 어두운 상 분율 CNN, 결정립 수 자유항 | 효과 없음 |
| 10-10 | 가장자리 보정 크기 추정, 잔차 탐침(776열), 깨끗한 이미지의 새 항 128개 | 남은 항 없음 |
| 10-11 | 판독기 보정 계수 축소 0.7배 (v31s) | CV 통과, public MSE +3.5 |
| 10-11 | 같은 판독기의 시드 평균, 노이즈 의존 기울기, 6개 분할 기반 블록 정답 | 효과 없음 |
| 10-15 | 물리 기반 함수(상별 Hall-Petch 혼합 법칙, Jensen 간극, Lee-Gurland 연속도), 분포 회귀, 잡음 제거 후 분할, 노이즈 이미지 신장 보정 | 모두 악화 또는 잡음 수준 |
| 10-15 | 이미지에서 경도를 바로 맞히는 CNN (y-CNN) | 안정성 검사 탈락 |
| 10-15 ~ 10-17 | EfficientNet 계열이 아닌 판독기(RegNetY, ResNet50-D), EfficientNetV2-L 판독기 | 단독으로도 약하고 섞어도 손해 |

## 9. 담당 역할

개인 참가 프로젝트다. 코드 구현과 실험 실행은 역할을 나눈 Claude Code 에이전트가 했고, 나는 다음을 맡았다.

- 목표와 위험 감수 수준을 정했다. 원래 목표는 public 10 이하였고, 넘은 직후 8점대로 올렸다가 분석 결과를 보고 방향을 바꿨다.
- 매일 낼 파일을 골랐다. 하루 5회 중 안전 1~2개, 나머지는 과감한 파일이라는 비율을 10-07에 정했다. "신중하게 검증할 것"과 "슬롯을 비우지 말 것"을 함께 요구했다.
- Public 점수의 용도를 제한했다. 어떤 변화를 넣을지 고르는 데만 쓰고 가중치나 강도를 맞추는 데는 쓰지 않게 했다.
- 한 대뿐인 GPU를 배분했다. 섹션마다 "섹션N 실행"으로 착수를 지시했고, 10-11 저녁부터는 이 프로젝트에 전용으로 배정했다.
- 저장소 공개와 그에 따른 비공개 항목을 정했다.

| 일시 (KST) | 결정 | 이어진 결과 |
|---|---|---|
| 10-05 | 다섯 갈래 병렬 구조, 공통 fold와 결과물 규약 | 모든 실험을 OOF로 비교하고 스태킹 |
| 10-06 | 저장소 공개. test 예측, 정답 사본, 대회 이미지는 올리지 않고 이미 올라간 파일은 히스토리에서 제거 | 공개 저장소로 생길 규칙 위반 소지를 막음 |
| 10-07 | 하루 5회 중 안전 1~2개, 나머지는 과감한 파일 | 이후 모든 제출 계획의 틀 |
| 10-10 23:59 | "과감한 판단을 내려서라도 준비할 것" | 10-11 과감한 라운드 (v29g, v30b) |
| 10-11 18:58 | 마감까지 GPU를 이 프로젝트에 전용 배정 | het 판독기 백본 탐색(섹션 14 ~ 28) |
| 10-15 11:11 | 검증된 강도의 구조 변경만 내고, 마지막 날에만 보험 파일을 허용 | 같은 날 9.9868로 10을 넘어 보험 파일은 쓰지 않음 |
| 10-15 12:56 | 9점대에 들어선 직후 목표를 8점대로 상향 | 새 방향 일괄 검증, 한계 확인 |
| 10-17 21:47 | 남는 슬롯에 과감한 파일 추가 | v38q8a 9.9496 (당시 최고) |
| 10-18 05:17 | 근소 개선 파일은 엄격한 조건으로 하루 2개까지 | v39p7b 9.9576 |
| 10-18 11:04 | 그날 마지막 슬롯도 과감한 파일로 | v39q8a4b 9.9434 (당시 최고) |
| 10-18 12:34 | 과감한 파일은 "현재 최고점을 이길 확률" 순으로 고른다 | 10-19 파일 선정 기준 |
| 10-19 00:35 | 남은 4회 모두 큰 하락을 노린 과감한 파일로 | v40b8a4 9.9433, 최종 |
| 10-19 00:36 | 마지막 GPU 섹션 28 실행 (B7 AdvProp 판독기) | 마지막 두 파일 |

## 10. 빠른 시작

대회 데이터(`open.zip`)는 저장소에 없다. 데이커에서 받아 `data/`에 푼다.

```bash
git clone https://github.com/jinw00ch01/microstructure-hardness-prediction.git
cd microstructure-hardness-prediction
pip install -r requirements.txt

# data/train/, data/test/, data/train.csv, data/sample_submission.csv
unzip open.zip -d data/

# 첫날의 베이스라인: fold, 특징, GBM, 임베딩 헤드, CNN, 블렌드
bash run_all.sh
```

het4와 판독기까지 가려면 다음 순서다. 판독기 학습은 GPU가 있어야 한다.

```bash
python -W ignore -m src.features --v3 --n_jobs 4      # 화질 지표가 든 특징 표
python -m src.het_blocks                               # het4, 유효 결정립 수
python -m src.het_cnn --prep                           # 판독기 학습용 정답 (깨끗한 train 267장)
python -m src.het_cnn --device cuda --epochs 32 --renders 4 --batch 12 --out ev2s_e32r4
```

최종 파일까지의 전체 순서와 고정된 파일 목록은 [pipeline/README.md](pipeline/README.md)에 있다. `pipeline/`의 스크립트는 원래 작업 환경의 절대 경로를 쓰므로 그대로는 돌지 않는다.

그림은 다음 명령으로 다시 만든다. 한글 라벨에는 NanumGothic 같은 한글 글꼴이 필요하다.

```bash
python tools/readme_figures.py NanumGothic-Regular.ttf NanumGothic-Bold.ttf
python tools/report_figures.py --fonts NanumGothic-Regular.ttf NanumGothic-Bold.ttf \
    --restored data_restored/train \
    --reader B8f=data/het_cnn/b5ns_locK_fsim/het_cnn_train.parquet \
    --reader AP4f=data/het_cnn/b4ap_locK_real5/het_cnn_train.parquet \
    --logs logs
```

`--restored`, `--reader`, `--logs`에 넘기는 파일은 저장소에 없는 학습 산출물이다. 없으면 그 그림만 건너뛴다.

## 11. 리포지토리 구조

```
.
├── README.md                 이 보고서
├── CLAUDE.md                 작업 규약 (fold, 결과물 형식, 역할 분담, 저장소 규칙)
├── requirements.txt
├── run_all.sh                첫날의 베이스라인 파이프라인
├── data/folds.csv            공통 5-fold
├── src/                      공용 파이프라인
│   ├── common.py             경로, create_timm (GitHub 릴리스 가중치 우선)
│   ├── folds.py              5-fold 생성
│   ├── features.py           수작업 미세구조 특징 (결정립, 상 분율, 기공, 신장·정렬, 화질)
│   ├── train_gbm.py          특징 기반 GBM과 선형 모델
│   ├── extract_embeddings.py 사전학습 백본 임베딩
│   ├── train_head.py         임베딩 헤드 (ridge, KRR, SVR)
│   ├── train_cnn.py          CNN 미세조정 (열화 증강, TTA)
│   ├── restore.py            복원 U-Net
│   ├── ensemble.py           NNLS 블렌드와 nested CV
│   ├── blend_cells.py        셀별 블렌드 (v14 ~ v18)
│   ├── het_blocks.py         결정립 분할, het4, 유효 결정립 수
│   ├── het_offset.py         깨끗한 이미지의 het4 보정 (v19)
│   ├── het_refine.py         het4 보정의 사전 등록 정밀화 검증
│   ├── het_cnn.py            het 판독기 CNN (렌더링, 학습, 예측, dump와 ingest)
│   ├── het_cnn_offset.py     판독기 보정항의 사전 등록 검증 (v22)
│   └── het_cnn_pick*.py, het_cnn_gridcheck.py   판독기 선택과 격자 점검
├── tools/
│   ├── fsim/                 열화 시뮬레이터 (fx_sim, degrade_sim), B1 레시피 학습 (het_fsim)
│   ├── a4/, n6/              판독기 변형 실험과 점검 도구
│   ├── readme_figures.py     데이터 예시, het4 예시, 판독기 학습 데이터 그림
│   └── report_figures.py     작업 과정 그림 11장
├── pipeline/                 최종 파일을 만든 스크립트 115개 (원본 그대로)
├── experiments/              실험별 OOF 예측과 점수, LEADERBOARD.md, eda/ 분석 스크립트와 노트
├── submissions/              블렌드 가중치와 설정 기록 (제출 csv는 없음)
├── notes/
│   ├── RESUME.md             날짜별 전체 진행 기록
│   └── handoff/              역할별 인계 노트, 노트북 GPU 학습 계획서
├── .claude/agents/           역할별 작업 지침
└── docs/
    ├── development-log.md    날짜순 개발 기록과 전체 제출 표
    ├── data/submissions.csv  제출 51회의 CV와 public 점수
    └── images/               보고서 그림
```

대회 데이터, test 예측, train 정답 사본, 학습된 모델 가중치, 중간 캐시(특징 표, 임베딩, 판독기 출력)는 대회 규칙과 용량 때문에 넣지 않았다.

## 12. 문서 지도

| 문서 | 내용 |
|---|---|
| [docs/development-log.md](docs/development-log.md) | 날짜순 개발 기록, 제출 51회 전체 표 |
| [pipeline/README.md](pipeline/README.md) | 최종 파일이 만들어진 순서, sha256으로 고정된 파일, 남아 있지 않은 코드 |
| [experiments/LEADERBOARD.md](experiments/LEADERBOARD.md) | 실험별 CV와 설정 |
| [experiments/eda/NOTES.md](experiments/eda/NOTES.md) | 데이터 분석 노트와 정정 기록 |
| [notes/RESUME.md](notes/RESUME.md) | 날짜별 진행 기록과 판정 근거 |
| [notes/handoff/laptop-gpu.md](notes/handoff/laptop-gpu.md) | 노트북 GPU 학습 계획서 (섹션 1 ~ 28) |
| [notes/handoff/](notes/handoff) | 역할별 인계 노트 |
| [CLAUDE.md](CLAUDE.md) | 작업 규약 |
| [.claude/agents/](.claude/agents) | 역할별 작업 지침 |

## 13. 한계와 다음 단계

- G1 이미지의 어두운 상 분율을 끝내 재지 못했다. 렌더로 학습한 상 분율 CNN도 효과가 없었다. 남은 오차에서 가장 큰 몫이다.
- 결정립 수가 적은 이미지에서 오차가 커지는 1/N 항이 정답 잡음인지 모델 오차인지 가르지 못했다.
- Public 점수 51개를 보고 조각을 골랐기 때문에 약한 선택 편향이 남았을 수 있다.
- `pipeline/`은 원래 작업 환경에서만 그대로 돈다. 저장소만으로 처음부터 끝까지 한 번에 다시 만드는 스크립트는 없다.
- 마지막 GPU 섹션 28의 결과로 만든 두 파일은 점수를 기록하지 못했다.

다음에 한다면 `pipeline/` 스크립트의 절대 경로를 환경 변수로 바꿔 저장소만으로 다시 빌드되게 하고, 판독기가 읽는 값에 어두운 상 분율을 넣는 방법을 다시 찾아볼 것이다.

---

## 부록: 대회 규칙 준수

| 규칙 | 지킨 방법 |
|---|---|
| 외부 데이터 금지 | 쓰지 않았다. 판독기와 복원 모델의 학습 이미지는 train 이미지를 다시 그리거나 열화시켜 만들었다 |
| test 이미지를 학습에 쓰지 않기 | 의사 라벨이나 test로 맞춘 스케일러가 없다. test 이미지는 이미지마다 따로 계산하는 특징 추출과 학습이 끝난 모델의 예측에만 썼다. 제출 전에 test 예측 변화의 크기를 train과 비교하는 점검은 있었지만(미리 정한 기준), 그 결과로 값을 맞추지 않았다 |
| 공개 라이선스 사전학습 가중치 | timm이 GitHub에 공개한 Apache-2.0 가중치만 썼다 (resnet18, EfficientNetV2-S/M/L, EfficientNet B3 ~ B8의 Noisy Student와 AdvProp, RegNetY, ResNet50-D 등) |
| 원격 API 모델 금지 | 쓰지 않았다. 모든 모델은 클라우드 CPU와 노트북 GPU에서 실행했다 |
| 하루 제출 5회 | 지켰다 |
| 공개 저장소 | 대회 데이터, 정답 사본, test 예측, 모델 가중치를 올리지 않았다. 섞여 들어갔던 test 예측은 10-06에 히스토리에서 지웠다 |

`docs/images/`의 그림은 대회가 끝난 뒤 보고서 이해를 돕기 위해 넣었다. train 이미지와 그 열화·복원 결과, 집계한 점수만 쓰고 test 이미지와 이미지별 정답값은 넣지 않았다.
