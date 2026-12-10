<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/loop-compact-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/loop-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/loop-dark.svg">
  <img src="docs/images/loop-light.svg" width="100%" alt="계장 루프 도면 형식으로 그린 처리 흐름. 현장(모터 3개·축 2개, USB 카메라) → 보드(Orange Pi 5: 맵 합성, 기준 다이 비교 검출, CNN 패턴 분류, 좌표 근거 검토, 베이즈 원인 추론) → 화면(대시보드). 레드라인 개정 D: 격자 간격을 갠트리 이동량 기준으로 바꿔 분석 불가 스캔 4개 → 0개.">
</picture>

# Wafer Defect XAI

**결함을 찾는 데서 멈추지 않고, 왜 그렇게 판정했는지와 어느 공정을 먼저 점검할지까지 답하는 웨이퍼 검사 시스템**

직접 구성한 스캔 장치로 결함을 넣은 Ø270 mm 모형 웨이퍼를 촬영하고, 검출 → 분류 → 근거 → 원인 추론을 한 흐름으로 잇습니다.

![결함 위치가 표시된 웨이퍼 맵과 다이별 양불 판정](docs/images/result-maps.jpg)

## 요약

- **풀려는 문제:** 검사 결과가 "불량"에서 끝나면, 원인 공정을 좁히는 일은 엔지니어의 해석에 남습니다.
- **만든 것:** 광학·모션 장치, 영상 정합, die-to-die 결함 검출, 패턴 분류(ADC), 판정 근거(XAI), 원인 가설과 점검 순서
- **중점:** 현상을 수치로 확인하고, 원인을 좁히고, 대책을 실물로 확인했습니다 → [문제 해결 사례](#문제-해결-사례)

| 구분 | 내용 |
|---|---|
| 성격 | 2026 졸업작품, 2인 팀 (2026.05 ~ 2026.11) |
| 장치 | Orange Pi 5, USB 카메라, 링 조명, 스텝모터 3개로 구동하는 X·Y 갠트리 |
| 기술 | Python, OpenCV, NumPy, Flask, PyTorch(학습), ONNX(추론), JavaScript |

## 제안

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/panel-proposal-compact-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/panel-proposal-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/panel-proposal-dark.svg">
  <img src="docs/images/panel-proposal-light.svg" width="100%" alt="제안: 결함 좌표에서 시작 → 학습 모델이 8가지 패턴 후보 점수 → 결함 좌표로 근거 재검토, 근거 없는 라벨 기각 → 원인 후보를 확률로 정렬하고 불확실성을 가장 줄이는 확인 항목부터 제시. 확정은 엔지니어가 기록.">
</picture>

<details>
<summary>텍스트로 보기</summary>

검사 결과가 '불량'에서 끝나면, 원인 공정을 좁히는 일은 엔지니어의 해석에 남습니다. 이 시스템은 판정마다 근거를 붙이고, 무엇을 먼저 확인할지까지 제시합니다.

1. **결함 좌표에서 시작** — 결함의 위치·크기·종류를 받는다. 지금은 직접 만든 장치가 다이 비교로 만든다.
2. **패턴 후보** — 학습 모델이 웨이퍼 맵의 8가지 패턴 점수를 낸다. 점수는 판정이 아니라 후보다.
3. **근거로 재검토** — 결함 좌표로 고리 각도·선 길이를 다시 재서, 근거가 없는 라벨은 이유와 함께 뺀다.
4. **점검 순서 제시** — 원인 후보를 확률로 정렬하고, 불확실성을 가장 많이 줄이는 확인 항목부터 묻는다.

엔지니어를 대신하지 않습니다. 판정 근거와 점검 순서를 내놓고, 확정은 사람이 기록합니다.

</details>

## 시스템 흐름

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/panel-flow-compact-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/panel-flow-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/panel-flow-dark.svg">
  <img src="docs/images/panel-flow-light.svg" width="100%" alt="시스템 흐름 다섯 단계와 현장 개념. 촬영·합성(영상 보정, 좌표 정합), 결함 검출 규칙 기반(die-to-die 검사), 패턴 분류 CNN 파라미터 47,352개(ADC), 근거 검토(결함 리뷰), 원인 추론 원인 후보 14가지(근본 원인 분석).">
</picture>

<details>
<summary>텍스트로 보기</summary>

맨 위 루프 도면의 순서대로 처리합니다. 현장 계기(모터·카메라)는 선 없는 원, 보드 안의 처리는 가로선이 있는 원, 화면은 네모 안의 원으로 그렸습니다.

| 단계 | 방법 | 반도체 검사에서 대응하는 개념 |
|---|---|---|
| 촬영·합성 | 조명 얼룩·렌즈 왜곡·노출 차이를 보정해 44장을 한 좌표계로 합성 | 영상 보정, 좌표 정합 |
| 결함 검출 | 다이들의 중앙값을 기준 다이로 삼아 차분, Particle · Scratch · Stain 분류 (규칙 기반) | die-to-die 검사 |
| 패턴 분류 | 직접 설계한 소형 CNN **WaferNet** (파라미터 47,352개, ONNX 191 KB), WM-811K·MixedWM38 학습, 8개 패턴 | ADC, 웨이퍼 맵 분석 |
| 근거 검토 | 결함 좌표로 고리 각도·선 길이를 측정해, 근거 없는 모델 라벨은 이유와 함께 기각 | 결함 리뷰 |
| 원인 추론 | 원인 후보 14가지의 확률 계산, 불확실성을 가장 많이 줄이는 점검 항목부터 제시 | 근본 원인 분석(RCA) |

</details>

## 목표 설계

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/panel-targets-compact-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/panel-targets-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/panel-targets-dark.svg">
  <img src="docs/images/panel-targets-light.svg" width="100%" alt="설계 목표 네 가지. 01 자동 검사 장비(달성, 한계: 위치 센서 없음). 02 결함 검출과 분류(달성, 결함 다이 96.9 %, 종류 96.8 %, 개발 스캔). 03 패턴과 공정 원인 분석(부분, 패턴 15/16, 원인 확률은 전문가 추정 우도). 04 통합 검사 프로그램(달성, 실제 장비 연동 없음).">
</picture>

<details>
<summary>텍스트로 보기</summary>

| 목표 | 확인한 범위 | 한계 |
|---|---|---|
| 01 자동 검사 장비 | 모터 3개·축 2개 갠트리가 다이 44곳에 멈춰 촬영, 원점 확인 전 스캔 차단 (달성) | 위치 센서 없음, 반복 정밀도 미측정 |
| 02 결함 검출과 분류 | 기준 다이 비교 검출, 결함 다이 96.9 % · 종류 96.8 % (개발 스캔, 달성) | 전면 오염은 위치 대신 재검사로만 |
| 03 패턴과 공정 원인 분석 | 패턴 점수를 좌표 근거로 재검토, 원인 후보 14가지 확률 정렬, 패턴 15/16 (개발 스캔, 부분) | 원인 확률은 전문가 추정 우도 기반 |
| 04 통합 검사 프로그램 | 보드 한 대에서 촬영~대시보드, 서버 자동 실행, 노트북 전용 창 (달성) | 실제 검사 장비 데이터 연동 없음 |

수치는 검출 기준을 조정할 때 쓴 같은 모형 웨이퍼 스캔으로 잰 값이며, 실제 공정 웨이퍼 정확도가 아닙니다.

</details>

## 문제 해결 사례

### 구동부 기동 · 하드웨어 디버깅

**1. 모터 제어 신호를 보낼 GPIO가 'Device or resource busy'로 거부됨**
- 분석: 라인마다 점유한 주체(consumer)를 조회해, 부팅 때 커널이 선점한 라인 3개를 찾았습니다. 그중 하나(Pin 26)는 SD카드 3.3 V 전원을 제어하는 라인이라, 잘못 건드리면 저장 장치가 분리돼 보드가 멈춥니다.
- 대책: 선점된 핀을 피해 배선을 옮기고(M2 방향 신호 → Pin 22), 위험한 라인은 코드에서 영구 차단 목록으로 관리했습니다.

**2. 배선과 코드가 맞는데 모터가 반응하지 않음**
- 원인: 드라이버 확장 보드에 레귤레이터가 없어 3.3 V 로직 전원이 들어가지 않았고, EN 핀이 풀업이라 연결하지 않으면 구동 금지 상태였습니다. 둘 다 일반 데이터시트만으로는 알 수 없는 부품별 차이였습니다.
- 대책: 보드의 3.3 V를 드라이버마다 병렬로 공급하고 EN 핀을 접지에 고정했습니다(정지 중 발열은 남은 과제). 전원은 한 분배점에서 각 드라이버로 나누고, 모터 전류 경로와 신호 접지를 분리해 한 점에서만 묶었습니다.

**3. 한 축만 과열되고 전류 조정이 듣지 않음**
- 분석: 의심 모듈을 정상 축 소켓으로 옮겨 시험하자 과열이 모듈을 따라 이동해, 소켓 보드나 모터가 아니라 모듈 불량으로 좁혔습니다(교차 교환). 멀티미터로 기준 전압(Vref)을 재 보니 두 모듈은 다이얼을 돌려도 1.58 V에 고정돼 있었습니다(목표 0.8 V).
- 대책: 불량 모듈을 교체 대상으로 분리하고, 이후 세 축의 Vref를 0.82 · 0.82 · 0.80 V로 맞췄습니다.
- 교훈: 전압을 한 번 재면 바로 가릴 수 있던 문제를 간접 증상으로 추정하느라 시간이 오래 걸렸습니다. 그래서 계측 장비 확보를 최우선 과제로 두었습니다.

### 검사 알고리즘

**4. 잡음(nuisance)을 지우는 규칙이 실제 결함(DOI)까지 지움**
- 현상: 원점이 어긋나자 격자선 옆 그림자가 '스크래치'로 검출됐고, 반대로 다이 경계 근처의 실제 스크래치는 격자선 잔차로 지워졌습니다.
- 분석: 잔차와 실제 결함의 측정값 분포를 비교했습니다. 밝은 격자선과 겹치는 비율은 잔차 0.78~1.00, 실제 스크래치 0.54 이하였고, 기울기와 폭도 서로 달랐습니다.
- 대책: 겹침 비율 75 % 이상은 잔차로 제외하고, 격자축에서 6° 이상 기울고 폭 1.2 mm 이상인 성분은 결함으로 남겼습니다.
- 확인: 해당 스캔의 놓침 3 → 0, 다른 스캔의 오검출은 늘지 않았습니다.

**5. 전면이 오염된 웨이퍼가 '양품'으로 판정**
- 원인: 같은 웨이퍼의 다이끼리 비교하므로, 대부분의 다이가 오염되면 기준 다이도 오염됩니다.
- 검토: 깨끗한 기준 웨이퍼와 비교하는 방식은 정상 웨이퍼에서 오검출이 10~17 다이 생겨 채택하지 않았습니다.
- 대책: 다이 밝기의 변동계수를 자체 점검해 0.25 이상이면 재검사로 넘깁니다 (전면 오염 0.29·0.56, 그 밖 0.22 이하).

**6. 모델이 고리 패턴을 다른 패턴으로 오판**
- 원인: 모델은 다이 단위 지도만 입력받아, 결함의 실제 모양과 위치를 모릅니다.
- 대책: 검출 좌표에 원을 맞추고 선 길이를 재는 **근거 검토** 단계를 모델 뒤에 추가했습니다. 모델 점수는 바꾸지 않고, 기각 이유를 기록에 남깁니다.
- 확인: [아래 예시](#판정-근거-예시)처럼 점수 1위 Local(0.96)을 기각하고 Donut + Scratch로 판정했습니다.

### 광학 · 좌표 정합

**7. 반사 때문에 맵 합성이 어긋남**
- 현상: 아크릴에 비친 링 조명과 카메라가 모든 사진의 같은 자리에 찍혀, 사진 간 이동량이 0으로 끌려갔습니다.
- 대책: 사진들의 공통 무늬를 빼고 반사 영역을 가린 뒤 정합하고, 겹침이 반사에 묻힌 방향은 갠트리 위치로 합성했습니다.
- 함께 발견: 주기적인 격자 때문에 카메라 축척을 19 % 틀리게 잰 값이 허용 범위(20 %)를 통과했습니다. 허용 범위를 6 %로 좁히고 최근 값의 중앙값을 기준으로 삼았습니다.

**8. 다이 번호가 좌우로 뒤바뀜**
- 분석: 정답과 비교하면 놓침 6 · 오검출 5였는데, 같은 결과를 좌우로 뒤집어 비교하면 둘 다 0이었습니다.
- 원인: 갠트리 +X 방향이 웨이퍼 좌표의 왼쪽이었습니다.
- 대책: 스캔 경로와 합성 맵에 축 방향 설정을 적용해 좌표계를 일치시켰습니다.

### 장비 안정성 · 판정 기준

**9. 보드가 하루 세 번 재부팅되고 파일이 손상**
- 분석: 로그까지 함께 사라져, 10초마다 온도·부하·메모리·클록을 디스크에 확정 기록하는 장치부터 만들었습니다. 이후 정지 직전 값이 정상(부하 0.3, 40 °C, 여유 메모리 2.4 GB)이고, 고성능 코어 연산이 시작될 때 멈춘다는 것을 확인했습니다.
- 대책: 순간 전력 부족으로 추정해 저전력 코어로 연산을 옮기고, 이후 5 V 3 A 전원으로 바꿨습니다. 전력을 직접 계측해 원인을 확정하지는 못했습니다.

**10. 위치 센서가 없는 갠트리의 원점 상실 → 인터록**
- 원인: 손으로 맞춘 원점을 시스템이 알 수 없어, 저장된 위치 기준으로 스캔이 어긋났습니다.
- 대책: 서버 시작·정지·초기화 뒤에는 원점을 확인하기 전까지 스캔을 차단합니다. 화면 버튼과 서버 양쪽에서 막습니다.

**11. 통계 관리 한계가 100 %가 되어 판정이 무력화**
- 원인: 평균 + 3σ(AEC-Q002 방식)로 수율 한계를 계산했는데, 이력이 일부러 결함을 넣은 시험 웨이퍼(불량 다이 36~64 %)뿐이었습니다.
- 대책: 관리 한계는 정상 생산 이력이 있어야 의미가 있다고 판단해, 10 % 고정값으로 바꾸고 이력 계산을 제거했습니다.

### 그 밖

- 둘레 다이 2곳이 자주 검사에서 빠짐 → 촬영 비율 기준 완화, 해당 놓침 28 → 0
- 맵 합성 반복 후 서버가 메모리 부족으로 종료 → 합성을 별도 프로세스로 분리, 서버 메모리 117 MB 유지
- USB 재연결 시 카메라 장치 번호가 바뀜 → 고정 이름으로 열고 끊기면 자동 재연결

상세 기록: [실측 데이터 분석과 최적화](docs/specs/realdata-optimization-20261118.md) · [양불 판정 기준 조사](docs/specs/inspection-criteria.md) · 커밋 이력

## 원인 공정을 추론하는 근거

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/panel-causes-compact-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/panel-causes-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/panel-causes-dark.svg">
  <img src="docs/images/panel-causes-light.svg" width="100%" alt="결함 분포와 원인 공정의 관계(개념도). 중심 대칭 공정 → Donut·Center(가스 유량 불균일, 플라즈마 밀도 편차). 접촉 공정 → Scratch·Local(CMP 패드·슬러리 오염, 이송 암 접촉). 가장자리 공정 → Edge-Ring·Edge-Loc(EBR 불량, 에지 그립 접촉). 결함 종류가 두 번째 단서.">
</picture>

<details>
<summary>텍스트로 보기</summary>

결함 분포에는 장비가 작동하는 방식이 남는다는 점을 이용합니다.

| 작동 방식 | 남기 쉬운 패턴 | 원인 후보 예 |
|---|---|---|
| 웨이퍼 중심에 대칭 (가스 분사, 플라즈마, 척 온도) | Donut, Center | 가스 유량 불균일, 플라즈마 밀도 편차, 척 온도 불균일 |
| 웨이퍼에 접촉 (CMP, 이송 암) | Scratch, Local | CMP 패드·슬러리 오염, 이송 암 접촉 |
| 가장자리 처리 (EBR, 그립) | Edge-Ring, Edge-Loc | EBR 불량, 에지 그립 접촉 |

결함 종류(Stain · Particle · Scratch)를 두 번째 단서로 씁니다.
영상만으로 구별하기 어려운 후보는 설비 로그 확인 항목(예: MFC 유량 기록)을 묻고, 답에 따라 확률을 다시 계산합니다.

</details>

## 판정 근거 예시

고리 모양 얼룩과 긴 긁힘이 함께 있는 시료입니다. 결함이 가운데가 빈 고리를 331° 둘러싸고 있었고, 다이 4개를 잇는 선이 있었습니다.

![패턴별 점수와 기각 표시](docs/images/pattern-scores.jpg)

![원인 가설별 확률](docs/images/cause-hypotheses.jpg)

원인 확률은 확정값이 아니라 전문가 추정값(가능도)으로 계산한 가설의 비중입니다.

## 하드웨어

![하드웨어 구성도](docs/images/hardware.jpg)

## 결과 (모형 웨이퍼 실측)

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/panel-results-compact-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/panel-results-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/panel-results-dark.svg">
  <img src="docs/images/panel-results-light.svg" width="100%" alt="시험 성적서. 결함 다이 검출률 187/193 96.9 %, 정상 다이 판정률 317/334 94.9 %, 결함 종류 일치율 181/187 96.8 %, 패턴 판정 15/16 93.8 %(추가 라벨 허용). 조건: 개발 스캔 기준, 실제 공정 웨이퍼 정확도 아님.">
</picture>

<details>
<summary>텍스트로 보기</summary>

| 항목 | 값 |
|---|---|
| 결함 다이 검출률 (capture rate) | 96.9 % |
| 정상 다이 판정률 | 94.9 % |
| 결함 종류 일치율 | 96.8 % |
| 정답 패턴을 빠짐없이 판정한 비율 | 93.8 % |

사람이 기록한 정답과 비교한 값입니다. 패턴은 정답 외 라벨이 더 붙은 경우도 맞음으로 셉니다.
검출 기준을 조정할 때 쓴 촬영이 포함되어 있어 독립 시험 결과가 아니며, 실제 공정 웨이퍼의 정확도가 아닙니다.

</details>

## 한계와 실제 라인 적용 과제

- 다루는 결함은 모형 위에 만든 mm 크기의 결함입니다. 실제 공정의 미세 결함 검사는 광학계와 알고리즘 요구가 다릅니다.
- 원인 추론의 가능도는 전문가 추정값이며, 현장 이력으로 다시 추정해야 합니다.
- 대부분의 다이가 같은 오염이면 불량 위치를 특정하지 못하고 재검사로 넘깁니다.
- 설비 데이터(FDC) 연동과 공정 보정(APC)은 구현하지 않았습니다.

## 로드맵

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/panel-roadmap-compact-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/panel-roadmap-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/panel-roadmap-dark.svg">
  <img src="docs/images/panel-roadmap-light.svg" width="100%" alt="로드맵(미구현). 현재 루프 M→CAM→MAP→DET→CNN→XAI→RCA→HMI에서 점선으로 갈라지는 계획: 결과 파일을 분류 단계로 입력(패턴 일치율), 리뷰 최소화와 샘플링(놓친 결함·리뷰 시간), 현장 이력으로 원인 우도 재추정(원인 1순위 적중률), 승인 범위 공정 보정(재발률).">
</picture>

<details>
<summary>텍스트로 보기</summary>

모형 검증 다음으로 제안하는 적용 순서입니다. 아직 구현하지 않았고, 단계마다 기존 방식과 병행해 비교한 뒤 넘어갑니다.

1. **실제 검사 결과로 입력 교체** — 모형 촬영 대신 검사 장비가 내는 결함 결과 파일(좌표·크기·종류)을 분류 단계에 바로 넣는다. 다이별 결함과 좌표를 받는 지점이 검출과 분리돼 있어, 패턴·근거·원인 단계를 재사용하는 것을 목표로 한다. *검증: 기존 판정과 병행해 패턴 일치율 비교*
2. **리뷰 최소화와 샘플링** — 근거가 맞는 웨이퍼는 리뷰 없이 넘기고, 근거가 어긋나거나 애매한 웨이퍼만 엔지니어에게 보낸다. 결함이 몰리는 구역을 리뷰·재검사 샘플에 우선 반영한다. *검증: 놓친 결함, 리뷰 건수와 시간*
3. **원인 확률을 현장 이력으로** — 지금의 원인 우도는 전문가 추정값이다. 설비 기록(FDC)·정비 이력과 반복 패턴을 대조하고, 원인이 확인된 과거 웨이퍼와의 유사도로 우도를 다시 추정한다. *검증: 원인 1순위 적중률, 필요한 확인 질문 수*
4. **승인 범위의 공정 보정** — 판정과 원인을 수치로 넘겨 다음 로트의 레시피를 미세 조정하는 폐루프로 넓힌다. 사람이 승인한 범위 안에서만 움직인다. *검증: 보정 전후 같은 패턴의 재발률*

</details>

## 설계 원칙

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/panel-perspective-compact-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/panel-perspective-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/panel-perspective-dark.svg">
  <img src="docs/images/panel-perspective-light.svg" width="100%" alt="설계 관점 네 가지. 판정에는 근거를(배치 근거와 기각 이유를 함께 남김). 확률은 가설의 비중(원인 29 %는 확정값이 아님). 애매하면 사람에게(재검사, 엔지니어 판정을 학습 라벨 후보로). 수치에는 조건을(개발 스캔·공개 데이터·실제 정확도를 섞지 않음).">
</picture>

<details>
<summary>텍스트로 보기</summary>

- **판정에는 근거를** — 패턴 라벨마다 왜 그렇게 봤는지(배치 근거), 왜 뺐는지(기각 이유)를 함께 남긴다. 모델 점수만으로는 판정하지 않는다.
- **확률은 가설의 비중** — 원인 1순위 29 %는 확정값이 아니라, 지금 증거로 계산한 가설의 비중이다. 영상만으로 구별이 어려우면 설비 기록을 묻는다.
- **애매하면 사람에게** — 애매한 다이는 재검사로 넘기고, 엔지니어의 확정 판정은 기록해 다음 학습 라벨 후보로 남긴다.
- **수치에는 조건을** — 개발에 쓴 같은 스캔으로 잰 값, 공개 데이터 시험값, 실제 공정 정확도를 섞어 말하지 않는다.

</details>

## English summary

Wafer Defect XAI is a two-person capstone project (2026.05–11). A self-built rig photographs a Ø270 mm model wafer: three stepper motors drive a two-axis gantry over 44 dies, a USB camera captures each die, and an Orange Pi 5 stitches the photos into one wafer map.

- **Detection** is rule-based die-to-die comparison against a median reference die, with particle / scratch / stain classification and a normal / defect / re-inspect verdict per die.
- **Classification:** a small CNN (WaferNet, trained on the public WM-811K and MixedWM38 datasets) scores eight wafer-map patterns. An evidence check re-measures ring angles and line lengths from defect coordinates and rejects labels the geometry does not support.
- **Root cause:** a Bayesian step ranks 14 process-cause hypotheses and proposes the check that reduces uncertainty most. The likelihoods are expert estimates.
- **Hardware bring-up:** resolved kernel-claimed GPIO lines (one of them the SD-card power rail), a missing driver logic supply and a pulled-up enable pin, and isolated a faulty driver module by cross-swap and Vref measurement.
- **Measured on the model wafer** (development scans that were also used for tuning): defect-die capture 96.9 %, normal-die 94.9 %, defect-type match 96.8 %, pattern 15/16. Public-dataset figures are not real-wafer accuracy.

---

<details>
<summary><b>실행 방법과 코드 구성</b></summary>

### 실행

```bash
./venv/bin/python app.py        # http://<보드 IP>:5000
```

보드를 켜면 서버가 자동으로 뜬다 (`launcher/wafer-inspection.service`, 설치 방법은 파일 첫 줄).
수동 실행 전에는 `sudo systemctl stop wafer-inspection` 으로 끈다 (카메라·포트를 같이 쓴다).

노트북(윈도우)에서는 `launcher/windows/` 의 두 파일을 받아 `build.cmd` 를 한 번 실행하면
`WaferDefectXAI.exe` 가 생긴다. 실행하면 검사 화면이 주소창 없는 전용 창으로 열린다.
보드 주소가 `192.168.137.2` 가 아니면 같은 폴더 `server.txt` 첫 줄에 `http://<주소>:5000/` 을 적는다.

| 화면 | 내용 |
|---|---|
| `/scan` | 카메라 미리보기, 갠트리 이동, 자동 스캔, 웨이퍼 맵 합성 |
| `/analysis` | 검출 → ADC 판정 → XAI 근거 → 능동 추론 → 공정 피드백 |

### 구성

| 파일 | 역할 |
|---|---|
| `app.py` | 웹 서버, 카메라 |
| `scan_service.py`, `scan_routes.py`, `scan_config.py` | 스캔 콘솔 (갠트리 구동 코드는 이 저장소 밖 `~/motor_test/gantry.py`) |
| `wafer_model.py` | 웨이퍼 규격(Ø270 mm, 다이 32 mm, 44다이)과 다이 배치 |
| `wafer_stitch.py` | 촬영본 → 한 장의 웨이퍼 맵 |
| `wafer_detect.py` | 기준 다이 비교 결함 검출 |
| `wafer_raster.py` | 다이·구역 판정 → 모델 입력 |
| `adc/` | 패턴 판정, XAI, 능동 추론, 공정 피드백 (`adc/cnn.py` 가 ONNX 추론) |
| `training/` | 패턴 분류 모델 학습 절차 (`venv-train`, 런타임에는 쓰지 않음) |
| `models/wafernet.onnx` | 운용 모델과 판정선 (`wafernet.json`) |

### 시험

```bash
./venv/bin/python -m unittest tests.test_adc tests.test_stitch tests.test_detect
```

</details>
