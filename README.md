# BCI_PROJECT
26 Fall BCI seminar class final-term project

## Unicorn EEG 왼팔/오른팔 움직임 의도 디코딩

g.tec **Unicorn Hybrid Black**(8채널, 250 Hz)에서 Bluetooth로 EEG를 받아
**녹화 → 필터링 → 전처리 → 특징 추출 → 분류(학습 세션 포함) → 실시간 디코딩**을 한 GUI에서 하는 실습용 예제입니다.
실시간 GUI와 오프라인 분석 스크립트가 **같은 Python 코드**(`bci/`)를 공유하므로, 오프라인에서 맞춘 전처리가 실시간에서도 똑같이 동작합니다.

```
Unicorn ─BT 시리얼─► acquisition ─► pipeline (HP → 노치 → 공간필터 → 대역통과) ─► features ─► LDA ─► P(오른팔)
                                 └─ Recording (.json/.npz/.csv) ─► scripts/analyze_offline.py
```

## 실행

### exe (Windows)
**Releases**에서 `MI_DECODER-windows.zip`을 받아 공유하면 됩니다.
압축을 모두 푼 뒤 `MI_DECODER` 폴더의 `MI_DECODER.exe` 실행 (zip 안의 `README.txt` 참고).

### 소스에서
```bash
pip install -r requirements.txt
python run_gui.py
```

## Unicorn 연결
1. Windows Bluetooth 설정에서 Unicorn(UN-xxxx.xx.xx)을 페어링 → COM 포트가 생깁니다 (보통 2개: '보내는'/'들어오는').
2. **Unicorn Suite / Recorder는 종료** (한 번에 한 프로그램만 장치를 열 수 있음).
3. GUI ①에서 `Unicorn (Bluetooth 시리얼)` + **보내는(Outgoing) COM 포트** 선택 → 연결.
   3초 안에 데이터가 없으면 다른 포트를 고르라는 안내가 뜹니다. 상단에 `250 Hz · 배터리 xx%`가 보이면 정상.

프로토콜은 g.tec 공개 문서(UnicornBluetoothProtocol)를 따릅니다:
시작 `61 7C 87`, 정지 `63 5C C5`, 45바이트 프레임 `C0 00 … 0D 0A`, EEG 24-bit × 4500000/50331642 μV.

헤드셋 없이 연습하려면 `시뮬레이터`를 고르세요 (DC 드리프트·60 Hz·눈 깜빡임·움직임 스파이크·후두엽 α가 섞인 합성 신호, 왼팔 → C4 ERD / 오른팔 → C3 ERD).

## 전처리 (왜 이 순서인가)
| 단계 | 기본값 | 목적 |
|---|---|---|
| 고역통과 | 0.5 Hz | Unicorn은 DC 결합 → 수천 μV 오프셋·드리프트 제거 |
| 노치 | 60 Hz | 한국 전원 잡음 |
| 공간 필터 | CAR | 모든 채널 공통 성분(후두엽 α 전파, 공통 잡음) 제거 → C3/C4 국소 변화 강조 |
| 대역통과 | 8–30 Hz | 움직임 준비·실행 시 감소하는 μ(8–13)/β(13–30) 리듬(ERD)만 남김 |
| 아티팩트 | 자동 · 상위 10% | 채널별 진폭(1–40 Hz, 추세 제거) 기준. 기준을 넘는 채널은 그 부분만 잘라내고(clip) 학습에 사용, **선택 채널의 과반**이 넘는 창만 제외. `고정 (μV)`·`제외 안 함`도 선택 가능 |
| 특징 | μ/β 대역별 log-power (또는 CSP) | 1초 창, 0.25초 간격 |
| 분류 | z-score + shrinkage LDA | 데이터가 적은 BCI에서 표준 |

모든 필터는 **인과(causal) IIR**이라 실시간과 오프라인 결과가 동일합니다 (`tests/test_core.py::test_chunked_equals_offline`).

## GUI 사용 순서
0. 연결 후 상단 **신호 품질**이 초록(양호)인지 확인 — 빨강이면 전극·기준·접지 접촉부터 점검
   (8–30 Hz rms < 30 μV, 전원 잡음 < 10 μV, 튐 < 500 μV 기준)
1. **학습 데이터 녹화** (기본: 클래스당 20 trial, 준비 2 s / 큐 4 s / 휴식 2–3 s)
2. **ERD · PSD 분석** 탭: 왼팔 → C4, 오른팔 → C3 파워 감소가 보이는지 확인
3. **학습 + 교차검증**: trial 단위 5-fold CV, 우연 수준(binomial p<.05) 함께 표시
4. **전처리 비교**: 같은 데이터로 전처리 단계를 하나씩 추가하며 정확도 비교
5. **실시간 디코딩** / **온라인 테스트**(큐 + 채점)
6. 녹화는 `.json`(HTML 버전과 호환) / `.npz` / `.csv`로 저장

## 분류 대상 · 응용 (v0.4)
- **분류 대상**(④·⑤ 칸): `왼손 / 오른손` 또는 `움직임 / 가만히`
  - 움직임/가만히: 큐 구간(양손) = 움직임, 큐 직전 준비 구간 + 기준선 = 가만히. 같은 캘리브레이션 녹화로 둘 다 학습 가능
- **응용 탭**: 학습 후 헤드셋을 연결한 상태에서 ▶ 시작
  - **1D 커서** (왼/오 모델): 목표 쪽으로 커서를 보내기. 판정 확률만큼 이동, 데드존 이하 무시
  - **Pong 패들** (왼/오 모델): 패들로 공 받기
  - **조명 스위치** (움직임 모델): P(움직임)이 기준 이상으로 일정 시간 유지되면 켜기/끄기, 또는 움직이는 동안 켜짐
  - **키보드로 테스트**: 헤드셋 없이 ←/→/Space로 동작 확인
  - **UDP 출력**: `127.0.0.1:5005`로 `{t, target, classes, p, valid}` JSON — 다른 프로그램에서 사용

## 학습 데이터 공유 (조원끼리)
- 캘리브레이션이 끝나면 **캘리브레이션 구간만 잘라** `문서\BCI_MI\recordings\mi_<피험자ID>_<날짜>_<n>L<n>R.npz`로 자동 저장
  (raw 8채널 μV + 큐 라벨 + 피험자·과제·패러다임·전처리 설정·신호 품질 메타데이터, 보통 1–3 MB)
- 수동: **학습 데이터 내보내기 (공유용)** 버튼
- 라벨: **0 = 기준선(가만히, 캘리브레이션 시작 시 기본 60초), 1 = 왼손, 2 = 오른손** —
  `trials` 배열 `[onset(샘플), label, 길이(초)]`. 예전 파일(0=왼, 1=오른)은 불러올 때 자동 변환
- 조원은 **불러오기**로 열면 헤드셋 없이 ERD 분석·학습·전처리 비교를 각자 해볼 수 있음
- Python: `Recording.load("mi_S01_....npz")` → `train(rec, PipelineConfig(...))`

## 오프라인 분석
```bash
pip install -r requirements-dev.txt
python scripts/analyze_offline.py sample_data/sample_simulated_32trials.json --compare --erd --plot erd.png
python scripts/analyze_offline.py rec.json --chans C3 Cz C4 --feature csp
```
Python에서 직접:
```python
from bci import Recording, PipelineConfig
from bci.model import train
from bci.analysis import erd_analysis

rec = Recording.load("rec.json")
model = train(rec, PipelineConfig(chans=(1, 3), spatial="car", feature="bandpower"))
print(model.cv.acc, model.cv.chance)
```

> `sample_data/`의 파일은 **시뮬레이터로 만든 합성 데이터**입니다 (실제 EEG 아님).

## 구조
```
bci/
  acquisition.py   Unicorn 시리얼 파서/스레드, 시뮬레이터, simulate_session()
  pipeline.py      인과 필터 파이프라인 (실시간/오프라인 공용)
  features.py      log-var, 대역 파워, CSP
  model.py         데이터셋 구성, LDA 학습, 교차검증, 전처리 비교 프리셋
  analysis.py      ERD%, 클래스별 PSD
  recording.py     Recording + json/npz/csv 입출력
  gui/main_window.py   PySide6 + pyqtgraph GUI
scripts/analyze_offline.py
tests/              pytest (프로토콜 디코딩, 필터, CSP, CV, 입출력)
web/index.html      이전 HTML 버전 (Web Serial, 설치 없이 실행)
bci_mi.spec         PyInstaller 설정
.github/workflows/build.yml   테스트 → Windows exe 빌드 → exe 자가 테스트 → artifact/release
```

## 개발 · 수정 흐름
- 브랜치에서 수정 → PR → Actions가 테스트 + Windows exe 빌드 + **빌드된 exe 자가 테스트(`--selftest`)** → 머지
- 로컬 테스트: `python -m pytest -q`

## 배포 · 업데이트
exe = **런타임**(Python·numpy·scipy·Qt, ~100 MB) + **코드**(`bci/`, 수백 KB). 코드만 바뀌면 앱이 작은 zip만 받아 교체합니다.

배포 절차 (자동):
1. 변경 PR에서 `bci/__init__.py`의 `__version__`을 올림 (예: `0.2.0`)
2. `requirements.txt`를 바꿨다면 `run_gui.py`의 `RUNTIME`도 +1 (전체 exe 재설치 필요)
3. `main`에 merge → Actions가 `v0.2.0` 태그·Release를 만들고 `MI_DECODER-windows.zip`(전체) +
   `bci-code-r<RUNTIME>.zip`(코드) + `.sha256` 업로드
- 버전을 안 올린 merge는 Release를 만들지 않음 (빌드·테스트만)
- 수동 배포도 가능: GitHub에서 `v*` 태그로 Release를 만들면 같은 파일이 붙음

앱 쪽 동작:
- 시작 시 GitHub Releases의 최신 버전 확인 (메뉴 `Help → Check for updates`로도 가능)
- 같은 RUNTIME의 코드 zip이 있으면 → 받아서 `%LOCALAPPDATA%\BCI_MI\updates`에 저장 → **다시 시작하면 적용**
- RUNTIME이 바뀐 릴리스면 → 릴리스 페이지를 열어 전체 exe를 받도록 안내
- 받은 코드가 import 단계에서 실패하면 자동으로 exe에 들어 있던 코드로 복귀.
  수동 복귀: `Help → Revert to base version` 또는 `MI_DECODER.exe --reset-updates`
- 업데이트 확인에는 **저장소가 public**이어야 합니다 (private 저장소의 Release는 로그인 없이 받을 수 없음)

## 주의
- C3/C4 두 채널 기준 실제 정확도는 보통 60–80%이며 개인차가 큽니다 (BCI illiteracy).
- '실제 움직임' 과제는 근전도(EMG) 아티팩트가 정확도를 부풀릴 수 있어요. 팔 외에는 움직이지 않도록 안내하세요.
- 이 예제는 움직이는/상상하는 **동안의 ERD**를 디코딩합니다. 움직임 **직전** 의도(MRCP, 0.1–3 Hz)는 별도 모드가 필요합니다.
