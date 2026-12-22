# 구현 출처 및 비교 조건 점검

점검일: 2026-12-21. 공통 pmixer SASRec 위 목적함수 이식 비교를 유지한다.

## 구현 출처

| 구성 | 확인한 소스 | 적용 범위 |
|---|---|---|
| SASRec | pmixer/SASRec.pytorch `26a8fa880f312c3700f8dcca5512d5854b257f4e` | 해당 PyTorch 포트의 모델을 사용. 저자 TensorFlow 전체 학습 파이프라인 재현과 구분 |
| GRU4Rec | hidasib/GRU4Rec_PyTorch_Official `d1fc31105577665d2f105de1c8d9a38d223a9a22` | 저자 모델·BPR-max·IndexedAdagradM. 프로젝트의 접두 이력 학습 어댑터 사용 |
| CORE | RUCAIBox/CORE `4d6996e79699f972e2e6220763f3ce2e4aa20d66` | CORE-trm 및 cosine CE를 프로젝트 입력에 적용 |
| DIN·DIEN | RUCAIBox/RecBole `9a6f63d8d4a5b989fe27955a833f813a6d86041e` | RecBole 구현의 모델·손실 사용. 원 저자 전체 파이프라인과 구분 |
| Item CPR Main | Qcactus/CPR `8f566dd642463dc1bc98c2d3c022e82a8e05a0de` | 공식 `cpr_loss` 함수 AST를 추출하여 연산 바인딩. 표본·백본·학습 루프는 공통 실험 어댑터 |
| S³-Rec MAP | RUCAIBox/CIKM2020-S3Rec `2a81540ae18615d88ef88227b0c066e5b74781e5` | 속성 예측 목적함수 이식 |
| CL4SRec·DuoRec | RuihongQiu/DuoRec `4ebc30d8b7d9465f854867887b127a0bbc38bc31` | 공통 SASRec 목적함수 이식. CL4SRec은 DuoRec 저장소의 구현 사용 |
| ICLRec | salesforce/ICLRec `3d9444178ac2a720b1664b91995dd0d58ce15337` | 의도 대조학습 목적함수 이식 |

점검한 저자/라이브러리 체크아웃의 추적 코드 변경은 없었다. pmixer 체크아웃은 정리 과정에서 문서·데이터·원래 학습 진입 파일 등이 삭제된 상태이나, 사용하는 `python/model.py`는 고정 커밋과 차이가 없었다. 따라서 전체 체크아웃이 깨끗하다는 표현은 사용하지 않는다.

`official_gru4rec_cpr.py`는 이전 접두 상태를 `no_grad()`로 계산하는 어댑터다. 원래 BPR-max 손실 사용과 원 논문 전체 순차 학습 절차의 동일성은 별개다. Base와 EBG는 이 어댑터를 공유한다.

## 첨부 검토의 지적과 조치

| 항목 | 확인 결과 | 조치 |
|---|---|---|
| 과거 Category CPR BCE 결과와 원래 손실 결과 혼용 | 이전 집계기의 참조 경로에 존재 | 현재 주 비교에서는 Base·Item Main·EBG의 해당 프로토콜만 사용 |
| 1시드 표준편차 0 표기 | 이전 표 생성 방식의 문제 | 표본 표준편차로 재집계. 1시드는 `± —`, 공통 시드 수 명시 |
| 다중 시점 감독량 | EBG는 최대 8전이, 기존 공통 주 손실은 마지막 표적 사용 | 단일 시점 Ablation과 함께 해석. 감독량 일치 대조는 별도의 검증 과제 |
| α 상한 | 기존 7점 탐색과 이후 조건부 1.5·2.0 탐색이 공존 | 실제 실행 방식 및 결과 버전 분리. 모든 방법의 9점 탐색 완료로 표기하지 않음 |
| 미사용 TEST 및 모든 지표 1위 표현 | 예전 README의 과장된 표현 | 현재 README는 연구용 TEST와 지표별 결과를 기록 |
| Item CPR Aux 백본 결과 | `item_cpr_transfer_runs`는 공통 BCE+Aux. `base`는 Item CPR Main의 내부 실행명 | 이전 설정 별도 표에 보존. 원래 손실+Aux의 완료 TEST는 아직 없음 |

## 동일 백본 비교표

`PAIRED_BACKBONE_TABLE.md`는 각 데이터셋·백본·평가 정책에서 Base, Item CPR Main, EBG의 공통 완료 시드로 평균과 표준편차를 계산한다. 각 행의 실제 원본 경로는 `PAIRED_BACKBONE_SOURCES.json`에 기록한다. 동일 조건 안에서만 최고 평균값을 굵게 표시한다.

이전 BCE+Aux 결과는 `LEGACY_ITEM_CPR_TRANSFER.json`과 `legacy_item_cpr_evidence/`에 보존한다. 해당 결과를 원래 손실+Aux 결과로 대체 표기하지 않는다.

공통 백본 목적함수 이식 비교를 유지한다는 결정에 따라 이번 점검으로 원 논문 전체 파이프라인 재학습을 시작하지 않았다. 진행 중인 비교 대기열과 가중치에는 변경을 가하지 않았다.
