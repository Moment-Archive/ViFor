# 베이스라인 출처 (2026-11-24 받음)

설계: `document/2026-11-24-baselines-design.md` · 환경: `scripts/setup_baselines_env.sh` (conda `baselines` = `local_edit` 복제 + yacs, albumentations, tensorboardX, torch-dct, opencv-python-headless, Cython, seaborn, jpegio; 전체 목록 `requirements-lock.txt`)

| 모델 | 코드 (`method/`) | 커밋 (커밋 날짜) | 라이선스 |
|---|---|---|---|
| CAT-Net v2 | `CAT-Net` ← github.com/mjkwon2021/CAT-Net | `5eb8590` (2026-10-15) | README 공지: 코드 Apache-2.0, 가중치·tampCOCO·compRAISE CC-BY 4.0 (LICENSE 파일은 HRNet 것만 있음) |
| PSCC-Net | `PSCC-Net` ← github.com/proteus1991/PSCC-Net | `53e5ff7` (2023-04-20) | MIT |
| MMFusion | `MMFusion-IML` ← github.com/idt-iti/MMFusion-IML | `33c1730` (2024-04-01) | 학술·비상업 (README) |
| MVSS-Net | `MVSS-Net` ← github.com/dong03/MVSS-Net | `cc2aed7` (2023-03-13) | 표기 없음 → 연구 용도로만 |
| IF-OSN | `ImageForensicsOSN` ← github.com/HighwayWu/ImageForensicsOSN | `42c2fe5` (2024-03-18) | MIT |
| ManTraNet | `ManTraNet-pytorch` ← github.com/RonyAbecidan/ManTraNet-pytorch (비공식 PyTorch 포팅, 공식 가중치 변환본) | `1af95cd` (2024-08-31) | 포팅 저장소 표기 없음. 원 가중치는 USC 학술·비상업 라이선스 |

## 가중치

`checkpoints/<모델>/SHA256SUMS`에 해시를 적었다. 저장소에 들어 있는 가중치는 아래에 해시를 적는다.

| 모델 | 표 A에 쓰는 파일 | 받은 곳 | 학습 데이터 (배포처 기준) |
|---|---|---|---|
| CAT-Net v2 | `CAT_full_v2.pth.tar` | **받지 못함**: 저자 Drive가 "소유자·편집자만 다운로드"로 잠김(11/24). 사용자가 브라우저나 Baidu(`ycft`)로 받기로 함 | FantasticReality, CASIA v2, IMD2020, tampCOCO, compRAISE |
| PSCC-Net | `checkpoint/{HRNet,NLCDetection,DetectionHead}_checkpoint/*.pth` | 저장소 안 | 저자 합성 데이터(COCO 기반 splicing·copy-move·removal 등). README에 어느 부분집합인지는 없음 |
| MMFusion | `ckpt/early_fusion_localization.pth`(국소화), `early_fusion_detection.pth`(탐지), 설정 `experiments/ec_example(_phase2).yaml` | 저자 Drive | CASIA v2, tampCOCO, IMD2020, FantasticReality (CAT-Net 분할) |
| MVSS-Net | `mvssnet_casia.pt` | 저자 Drive | CASIA v2 |
| IF-OSN | `detector_weights.pth` (+ `OSN_UNet_weights.pth`, 학습용 OSN 잡음 모델) | 저자 Drive | README에 명시 없음 |
| ManTraNet | `MantraNet/MantraNetv4.pt` | 포팅 저장소 안 | 비공개 IMC385 사전학습 + 합성 조작 4종 |

저장소 안 가중치 sha256:
```
a17581e8a3489a360257a266ca9b2db1b7c9b43337fbcc4aeb8d751f593f66f5  PSCC-Net/checkpoint/DetectionHead_checkpoint/DetectionHead.pth
d3b21edc4930187a6801cc818bd7b999fb5d8078d8f2e2193572e91ea5160096  PSCC-Net/checkpoint/HRNet_checkpoint/HRNet.pth
11ea3461253cf059b299ad4b6b89008485f94a2d2b2da83ec28c2282a095b00b  PSCC-Net/checkpoint/NLCDetection_checkpoint/NLCDetection.pth
365a6dcfadd03845dae236f3cd8ba32b302413846a134ee68309e5048294dd97  ManTraNet-pytorch/MantraNet/MantraNetv4.pt
```

MMFusion은 논문이 본 모델로 제시한 early fusion + FRD 디코더(MixCMNeXtMHSA-B2, `ec_` 설정)를 쓴다. 논문 표 IV의 CocoGlide F1(고정 0.5, 반전 지도와의 최댓값)은 MMFusion 0.591, late fusion 0.574, early fusion(FRD 없음) 0.553이다(조사 에이전트가 요약 추출한 값이라 G1에서 확인). late fusion·ablation 가중치는 받았지만 쓰지 않는다.

## 호환 수정

공식 코드는 `# [local_edit]` 표시로만 고친다. 바뀐 내용은 `git -C method/<저장소> diff`로 본다. (각 Task에서 채움)
