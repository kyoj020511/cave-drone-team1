# Cave Drone Sim

GPS가 없는 동굴에서 드론 여러 대로 탐사하고, 목표물을 찾아 보고하고, 입구로 돌아오는 시뮬레이터입니다. DARPA SubT Challenge를 단순하게 줄인 형태입니다.

시뮬레이션은 Python이 합니다. PyBullet으로 충돌과 LiDAR를 계산하고, 드론 운동과 통신, 채점도 Python 쪽에서 처리합니다. 브라우저의 Three.js 뷰어는 Python이 보내 주는 동굴, 드론, LiDAR 점, 궤적, 통신 링크를 그리기만 합니다.

**텀 프로젝트(동굴 구조, rescue_easy)는 설치한 뒤 [2. 텀 프로젝트 빠른 시작](#2-텀-프로젝트-빠른-시작)부터 보세요.** 데모 실행, 키보드 비행, PID, 경로 계획 순서로 안내합니다. 규칙과 채점은 [학생 가이드](docs/student_guide.md)에 있습니다.

**Team 1:** 에이전트는 `agents/team1.py`(v19r55, 최종 제출 버전)입니다.
- 기본 과제: 시드 0–99에서 100/100 성공, 랩타임 중앙값 287.9 s
- `--target-error 20` 도전 과제: 시드 0–99에서 100/100 성공, 랩타임 중앙값 328.1 s

설계, 실패 사례 분석, 검증 결과는 [Team 1 보고서](docs/team1_report.md)에, 실패 기록(로그, 궤적)은 [docs/team1_evidence](docs/team1_evidence/)에, 시연 영상은 [docs/team1_demo_seed0.mp4](docs/team1_demo_seed0.mp4)에, 시드별 결과는 [시드별 결과표](docs/team1_results.md)에, 발표 준비 자료는 [발표 정리](docs/team1_presentation.md)에 정리했습니다. 여러 시드를 한 번에 검증하려면 `python tools/team1_eval.py --seeds 0-99 --jobs 4`나 `python tools/team1_eval.py --seeds 0-99 --target-error 20 --jobs 4`를 실행합니다(메모리 8 GB에서 `--jobs 8`은 메모리가 모자랐습니다).

### Team 1 목표 점검

마지막 점검: 2026-12-17 (사이클 3, 최종). 기준은 [학생 가이드](docs/student_guide.md) 8장의 평가 예시와 팀이 정한 랩타임 목표입니다.

| 항목 (비중) | 목표 | 현재 수준 | 달성 |
|---|---|---|---|
| 기본 성공 (40%) | 숨긴 시드 10개, 오차 0에서 모두 성공 | 시드 0–99에서 100/100 성공. 가장 센 충돌 1.28 m/s(파손 기준 2.0 m/s) | 달성 |
| 랩 타임 (15%) | 성공한 판의 중앙값, 팀 간 순위. 팀 목표는 200 s대(300 s 미만), 다음 목표 280 s 미만 | 중앙값 287.9 s(사이클 1: 289.0 s). 같은 시드 80개 짝 비교로 평균 −1.84 s. vDEMO 395 s보다 107 s 빠릅니다. 다른 팀 기록은 모릅니다 | 300 s 미만 달성, 280 s 미만은 미달(7.9 s 남음), 순위는 미확인 |
| 도전 과제 (15%) | `--target-error 20` 성공률 | 시드 0–99에서 100/100 성공(vDEMO 28/32). 사이클 1 버전은 처음 보는 시드 50–69에서 18/20이었고, 원인 2가지를 고친 뒤 처음 보는 시드 70–99도 30/30이었습니다 | 달성 |
| 보고서 (25%) | 설계, 실패 사례 분석, 시드별 결과표 | [Team 1 보고서](docs/team1_report.md)를 설계(지도·경로·비행 제어·귀환) → 실패 사례 분석 → 검증 순서로 정리했습니다. 실패 사례 5건(도전 시드 50, 58, 12, 24, 기본 과제 후보)마다 로그 발췌, 궤적 그림, 원인, 수정 코드, 재검증 결과를 넣었습니다. 원본 로그와 궤적은 [team1_evidence](docs/team1_evidence/)에, 200판 결과는 [시드별 결과표](docs/team1_results.md)에 있습니다 | 달성 |
| 시연 영상 (제출물) | 뷰어 화면 녹화 1개 | [docs/team1_demo_seed0.mp4](docs/team1_demo_seed0.mp4): 기본 시드 0, 이륙부터 착륙(287.4 s)까지 4분 53초, 1920×1080 | 달성 |
| 코드 (5%) | 읽을 수 있는 코드 | `agents/team1.py` 1,177줄. 모듈 설명과 상수마다 주석이 있습니다. 다만 버전별 변경 메모(`v19r..`)가 많아 제출 전에 정리하는 편이 좋습니다 | 부분 달성 |
| 규칙 준수 | `maps/` 정답 파일, 시뮬레이터 내부, 다른 팀 코드를 쓰지 않음 | 에이전트는 `obs`와 `info`만 씁니다. 맵 정답 파일은 분석 스크립트에서만 읽었습니다 | 달성 |

**마무리:** v19r55를 최종 버전으로 정했습니다. 마지막 사이클에서 시험한 목표 방향 가중치 5는 기본 시드 26에서 코스 이탈이 나서 버렸습니다. 280 s 미만은 이루지 못했습니다. 탐사 구간(약 155 s)이 최단 경로 기준(약 125 s)보다 약 30 s 길고, 줄이려면 갱도 오르기와 탐사 경로 선택을 바꿔야 합니다. 제출물 3개(코드, 보고서, 시연 영상)를 모두 갖췄습니다.

학생이 작성하는 코드는 `cavesim.api.Agent`를 상속한 Python 클래스 하나이고, 드론마다 인스턴스가 하나씩 만들어집니다.

## 1. 설치 (처음 한 번)

Windows 기준입니다. 아래 상자 안의 명령을 순서대로 복사해서 붙여 넣으세요. 20분쯤 걸립니다.

### 1단계. Miniforge 설치

1. https://github.com/conda-forge/miniforge/releases/latest 에서 `Miniforge3-Windows-x86_64.exe`를 받아 실행합니다.
2. 설치 창에서 **Just Me**를 고르고, 나머지는 기본값 그대로 **Next**만 누릅니다. 관리자 권한은 필요 없습니다.
3. 시작 메뉴에서 **Miniforge Prompt**를 엽니다. 이후 명령은 전부 이 창에 입력합니다.

**성공 확인**: Miniforge Prompt에 아래를 입력했을 때 버전 번호가 나오면 됩니다.

```
mamba --version
```

> 왜 pip이 아니라 Miniforge인가요? 시뮬레이터가 쓰는 PyBullet은 PyPI(pip)에 Windows용 설치 파일이 없습니다. conda-forge에는 있어서 Miniforge로 설치합니다.

### 2단계. 코드 받기

**주의: 폴더 경로에 한글이 들어가면 안 됩니다.** 설치 도구(mamba)가 한글 경로를 읽지 못합니다. `바탕 화면`이나 `문서` 아래가 아니라 `C:\work`에 받으세요.

git이 있으면:

```
mkdir C:\work
cd /d C:\work
git clone https://github.com/JoonHaJang/cave-drone-sim.git cave-drone-sim
cd cave-drone-sim
```

git이 없으면 GitHub 저장소 페이지에서 **Code → Download ZIP**으로 받습니다. `C:\work`에 압축을 풀고, 풀린 폴더 이름(`cave-drone-sim-main`)을 `cave-drone-sim`으로 바꾼 뒤 아래를 입력합니다.

```
cd /d C:\work\cave-drone-sim
```

**성공 확인**: `dir`을 입력했을 때 `setup_windows.bat`, `environment.yml`, `cavesim` 폴더가 보이면 됩니다.

### 3단계. 환경 설치

```
setup_windows.bat
```

패키지를 내려받느라 5~10분 걸립니다. 끝나면 마지막에 이렇게 나옵니다.

```
numpy BLAS ok
20 s hover test on small_2 ok (PyBullet collision + LiDAR)

OK. Next: python -m cavesim.run
```

`[error] The folder path contains Korean...`이 나오면 2단계로 돌아가 영문 경로로 옮기세요. 그 밖의 오류는 [9. 문제 해결](#9-문제-해결)을 보세요.

### 4단계. 첫 실행

```
conda activate cave-drone
python -m cavesim.run
```

브라우저에 동굴과 드론 3대가 보이면 설치가 모두 끝난 것입니다. 실행 방법은 [3. 실행하기](#3-실행하기)에 자세히 있습니다.

### 설치 스크립트가 하는 일

`setup_windows.bat`은 아래 세 줄을 실행합니다. 스크립트가 안 되면 직접 입력해도 됩니다.

```
mamba env create -f environment.yml -y
conda activate cave-drone
python -m cavesim.check
```

- `environment.yml`: 실제 설치에 쓰는 패키지 목록입니다(PyBullet 포함).
- `requirements.txt`: 같은 목록에서 PyBullet만 뺀 pip용 파일입니다. 이것만으로는 시뮬레이터가 돌아가지 않으니 설치에는 쓰지 마세요.

## 2. 텀 프로젝트 빠른 시작

텀 프로젝트는 `rescue_easy` 동굴에 드론 1대를 보내 생존자를 찾고, 기지로 돌아와 착륙시키는 과제입니다. 규칙과 채점은 [학생 가이드](docs/student_guide.md)에 있습니다. 이 장에서는 먼저 데모를 돌려 보고, 키보드로 직접 날린 경로를 PID로 따라가게 만든 다음, 지도와 경로 계획까지 단계를 밟아 팀 에이전트를 만듭니다.

아래 명령은 모두 Miniforge Prompt에서 프로젝트 폴더로 이동하고 `conda activate cave-drone`을 실행한 뒤에 입력합니다([3-1](#3-1-매번-시작할-때)).

### 2-1. 데모 에이전트(vDEMO) 보기

vDEMO는 교수자가 만든 참조 에이전트(`agents/planner.py`)입니다. LiDAR로 지도를 만들고 A*로 경로를 계획해 생존자까지 갔다가, 기지로 돌아와 착륙합니다.

```
python -m cavesim.run --agent agents.planner --map rescue_easy --drones 1 --lidar lite --wait
```

- 브라우저가 열리고 뷰어가 접속하면 비행을 시작합니다(`--wait`).
- 시드 0에서는 랩 타임 373 s로 성공합니다. 계산량이 많아서 시뮬레이션 시간이 실제 시간보다 2~3배 느리게 흐릅니다. 뷰어 왼쪽 위의 `시간`은 시뮬레이션 시간입니다.
- 결과만 빨리 보려면 끝에 `--headless`를 붙입니다. 끝나면 `"success": true`와 `"lap_time_s"`가 출력됩니다.
- 미션이 끝나도 서버는 계속 켜져 있습니다. 다시 실행하기 전에 `Ctrl+C`로 끄세요.
- 동굴이 너무 어둡거나 밝으면 주소 끝에 `&light=N`을 붙여 조명 배율을 바꿉니다(기본 5). 예: `http://localhost:8000/viewer/?ws=8765&light=8`

vDEMO 코드는 읽고 아이디어를 얻는 데만 쓰세요. 복사해서 제출하면 안 됩니다.

### 2-2. 0단계: 키보드로 직접 날리기

```
python -m cavesim.run --agent agents.manual --map rescue_easy --drones 1 --lidar lite --wait
```

키 입력은 뷰어 창을 한 번 클릭한 뒤부터 드론에 전달됩니다.

| 키 | 동작 |
|---|---|
| ↑ / ↓ | 기수 방향으로 앞 / 뒤 |
| ← / → | 왼쪽 / 오른쪽으로 회전 |
| A / D | 왼쪽 / 오른쪽으로 옆걸음 |
| W / S | 상승 / 하강. S를 누르지 않으면 바닥에서 1.2 m 높이를 지킵니다 |
| Shift | 속도 두 배 |
| L | 착륙. 착륙하면 다시 뜰 수 없습니다 |

자동 회피도 지도도 없습니다. 1인칭 화면(`V` 키로 크게)을 보면서 직접 피해야 하고, 2 m/s보다 빠르게 벽에 부딪히면 추락합니다. 생존자까지 갔다가 기지로 돌아와 `L`로 착륙하면 한 번 완주한 것입니다.

비행하는 동안 매 틱(0.1 s) 상태가 `runs\manual_날짜_시각.jsonl`에 한 줄씩 기록되고, 실행할 때마다 새 파일이 생깁니다.

```
{"t": 12.3, "pos": [14.2, -0.8, 1.9], "yaw": 0.05, "gps": [14.1, -0.6, 2.4], "keys": ["arrowup"], "survivor": false}
```

`pos`와 `yaw`는 에이전트가 받는 추정값(`obs.pos`, `obs.yaw`)입니다. `gps`는 동굴 밖에서만 값이 있고, 생존자가 탐지기에 잡혀 있는 동안은 `survivor`가 `true`입니다.

### 2-3. 1단계: 기록한 경로를 PID로 따라가기

먼저 키보드 기록을 경유점 목록으로 바꿉니다. 파일 이름은 실제로 생긴 이름으로 바꿔 넣으세요.

```
python -m agents.waypoints runs\manual_20261102_101500.jsonl
```

지나온 길에서 2 m마다 위치를 하나씩 골라 `runs\route.json`에 저장합니다. 간격은 `--step 3`처럼 바꿀 수 있습니다. 다음으로 PID 추종 에이전트를 팀 파일로 복사해 실행합니다.

```
copy agents\pid_follower.py agents\team1_pid.py
python -m cavesim.run --agent agents.team1_pid --map rescue_easy --drones 1 --lidar lite
```

`pid_follower.py`는 경유점을 하나씩 겨냥하다가 1 m 안에 들어오면 다음 경유점으로 넘어가고, 마지막 경유점에 닿으면 착륙합니다. 비어 있는 곳은 `PID.update()`의 TODO(P, I, D 항)와 게인 `KP, KI, KD`입니다. 채우기 전에는 드론이 출발점에 떠 있기만 합니다.

매 틱의 위치 오차와 속도 명령은 `runs\pid_log.csv`에 남습니다. 엑셀이나 matplotlib으로 그려 보며 게인을 맞추세요. P만으로 시작하고, 경유점 근처에서 흔들리면 D를, 한쪽으로 계속 밀리면 I를 더합니다.

기록한 시드(기본 0)에서 완주했으면 `--seed 1`, `--seed 2`로도 돌려 보세요. 오도메트리 오차는 시드마다 달라서, 기록한 좌표만 따라가면 좁은 통로에서 벽에 닿을 수 있고, 2단계부터 이 문제를 다룹니다.

### 2-4. 2단계부터: 지도와 경로 계획

이번에는 경로를 미리 기록해 두지 않습니다. 비행하면서 LiDAR로 지도를 만들고 그 위에서 길을 찾습니다. `agents\template.py`에서 시작해 [학생 가이드 4장](docs/student_guide.md#4-단계별-진행-권장)의 순서대로 GPS로 입구까지 가기, 지도, 안전 비행, A*와 프런티어 탐사, 귀환과 착륙을 만들고 여러 시드로 확인하세요. 1단계에서 만든 PID 제어기는 계획한 경로를 따라갈 때 그대로 쓸 수 있습니다. vDEMO가 같은 문제를 어떻게 풀었는지는 `agents/planner.py` 맨 위 설명에 요약돼 있습니다.

## 3. 실행하기

### 3-1. 매번 시작할 때

1. 시작 메뉴에서 **Miniforge Prompt**를 엽니다.
2. 프로젝트 폴더로 가서 환경을 켭니다. 줄 맨 앞이 `(base)`에서 `(cave-drone)`으로 바뀌면 됩니다.

   ```
   cd /d C:\work\cave-drone-sim
   conda activate cave-drone
   ```

3. 시뮬레이터를 실행합니다.

   ```
   python -m cavesim.run
   ```

4. 브라우저가 자동으로 열립니다. 안 열리면 주소창에 http://localhost:8000/viewer/?ws=8765 를 입력합니다.
5. 끝낼 때는 Miniforge Prompt 창에서 `Ctrl+C`를 누릅니다. 임무가 끝나도 서버는 켜진 채로 남아 있으니, 다시 실행하기 전에 꼭 `Ctrl+C`로 끄세요. 안 끄고 또 실행하면 포트가 이미 사용 중이라는 오류가 납니다.

### 3-2. 뷰어 조작

- 마우스 왼쪽 드래그: 회전 / 오른쪽 드래그: 이동 / 휠: 확대·축소
- 아래 버튼: 일시정지, 배속(0.5x~최대), 표시 항목 켜고 끄기
- `동굴` 슬라이더: 동굴 벽 투명도. 낮추면 안쪽 드론이 잘 보입니다.
- 왼쪽 위 드론 이름을 누르고 `선택 드론 따라가기`를 켜면 카메라가 그 드론을 따라갑니다.
- 오른쪽 위 작은 화면은 선택한 드론의 1인칭(FPV) 화면입니다. 기체 앞에 고정된 카메라에서 본 모습이라, 동굴 안은 드론 조명이 닿는 곳만 보입니다. 화면 왼쪽 위에는 속도, 벽까지 거리, 공기 교란 크기가 나오고 오른쪽 위에는 자세와 배터리가 나옵니다. 가운데 점선은 인공 수평선입니다.
- `V` 키나 `FPV 크게` 버튼을 누르면 1인칭 화면이 전체 화면으로 커지고, 한 번 더 누르면 돌아옵니다. 숫자 키 `1`~`9`로 드론을 고를 수 있습니다. 아래 `1인칭(FPV)` 체크박스를 끄면 작은 화면이 사라집니다.
- 임무가 끝나면 화면 가운데에 최종 점수가 뜹니다. 누르면 닫힙니다.

### 3-3. 센서 창

왼쪽 위에서 드론을 고른 뒤 `선택한 드론의 센서 창 열기` 아래 버튼을 누르면, 그 센서만 보여 주는 창이 따로 열립니다. 창마다 위쪽에서 드론을 바꿀 수 있고, 차트 위에 마우스를 올리면 값이 나옵니다.

| 버튼 | 보여 주는 것 |
|---|---|
| LiDAR | 거리 영상(32채널 × 512방위)과 위에서 본 수평 스캔 |
| IMU | 가속도계·자이로 3축, 240 Hz 원시값 |
| 고도 | 기압 고도와 실제 고도, 하방 거리센서 |
| 위치 추정 | 오도메트리 궤적과 실제 궤적, 오차 |
| 상태 | 통신 연결, 자세(추정/실제), 탐지된 목표물 |

점선으로 그려진 "실제" 값은 교수자 확인용 정답이고, 에이전트는 받지 못합니다.

창이 안 열리면 브라우저의 팝업 차단을 `localhost`에 대해 풀어 주세요.

### 3-4. 드론 3D 모델

드론은 `drone_3d_model/drone.glb`로 그려집니다. 이 프로젝트에서 Blender로 직접 만든 모델이라 외부 라이선스 제약이 없습니다(CC0). 모양은 대학 연구실에서 흔히 쓰는 연구용 쿼드콥터입니다. 원통형 카본 팔, 모터 밑 착륙 다리, 앞쪽 스테레오 카메라, 배 밑 배터리가 있고, 지하라 GPS 안테나는 없습니다. 치수는 시뮬레이터의 기체 사양(`cavesim/config.py`)과 같습니다(다리만 LiDAR 퍽보다 길게 그렸습니다). 앞 팔에 빨간 등, 뒤 팔에 초록 등이 있어 기수 방향이 보입니다. 모양을 바꾸려면 `drone_3d_model/build_drone.py`를 고친 뒤 다시 만듭니다.

```
"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" --background --factory-startup --python drone_3d_model/build_drone.py
```

모델 파일이 없으면 드론이 색 공으로 그려지고, 시뮬레이션과 채점은 똑같습니다.

0.5 m짜리 모델은 멀리서는 거의 보이지 않아서, 카메라가 7 m보다 멀어지면 색 공과 방향 원뿔이 같이 그려집니다.

### 3-5. 내 에이전트로 실행

`agents\template.py`를 복사해 팀 파일을 만들고, `--agent`로 지정합니다.

```
copy agents\template.py agents\team1.py
python -m cavesim.run --agent agents.team1
```

코드를 고친 뒤에는 `Ctrl+C`로 끄고 다시 실행합니다. 에이전트에서 오류가 나면 Miniforge Prompt에 오류 내용이 찍히고, 그 드론은 그 틱 동안 제자리에 멈춥니다.

### 3-6. 자주 쓰는 실행 예

```
:: 드론 4대, 위치 오차 크게
python -m cavesim.run --agent agents.team1 --drones 4 --odom hard

:: 다른 맵으로
python -m cavesim.run --map small_2

:: 뷰어 없이 점수만. 여러 번 비교할 때는 lite가 훨씬 빠릅니다
python -m cavesim.run --agent agents.team1 --headless --lidar lite

:: 공기 교란 끄기 (알고리즘 디버깅용) / 더 세게
python -m cavesim.run --agent agents.team1 --aero off
python -m cavesim.run --agent agents.team1 --aero hard

:: 새 맵 만들기 (maps\medium_7 이 생김)
python -m cavesim.cavegen --size medium --seed 7

:: 종유석·석순을 두 배로
python -m cavesim.cavegen --size medium --seed 7 --name medium_7_dense --speleothems 2
```

`--speleothems`는 종유석·석순 밀도 배율입니다. `0`이면 하나도 만들지 않고 `2`면 두 배로 만듭니다. 시드가 같으면 밀도를 바꿔도 통로 모양과 목표물 위치는 그대로입니다.

### 3-7. 옵션 전체

| 옵션 | 뜻 | 기본값 |
|---|---|---|
| `--agent agents.explorer` | 사용할 에이전트 모듈. `모듈:클래스`도 됩니다 | `agents.explorer` |
| `--map medium_1` | `maps` 아래 폴더 이름 | `medium_1` |
| `--drones 3` | 드론 수 (1~9) | 3 |
| `--odom hard` | 오도메트리 품질: `perfect`, `default`, `hard`, `off`(위치를 주지 않음) | `default` |
| `--lidar lite` | LiDAR 사양: `os0-32`(실제 센서 사양), `lite`(빔 1/4, 약 4배 빠름), `ideal`(잡음 없음) | `os0-32` |
| `--imu datasheet` | IMU 잡음: `flight`(로터 진동, 스케일·정렬 오차 포함), `datasheet`(데이터시트 잡음만) ([센서 문서](docs/sensors.md)) | `flight` |
| `--aero hard` | 암벽 근처 공기 교란: `off`, `default`, `hard` ([6장](#6-동굴-지형과-공기)) | `default` |
| `--seed 0` | 센서 잡음 시드. 같은 시드면 같은 결과가 나옵니다 | 0 |
| `--speed 5` | 실시간 대비 배속, 0이면 최대 속도 | 1 |
| `--headless` | 뷰어 없이 점수만 출력 | |
| `--wait` | 뷰어가 접속한 뒤에 시작 | |
| `--no-browser` | 브라우저를 자동으로 열지 않음 | |
| `--http-port`, `--ws-port` | 뷰어 포트 | 8000, 8765 |

맵 크기는 `small`, `medium`, `large` 세 가지입니다.

### 3-8. 화면에 보이는 것

- 드론 모델 또는 색 공: 드론의 실제 위치. 색 공 앞쪽 원뿔이 머리 방향입니다.
- 밝은 원뿔: 종유석, 석순, 석주입니다.
- 같은 색 와이어 공과 점선: 드론이 *추정한* 위치와 궤적입니다. 실제 위치와 벌어지는 만큼이 오도메트리 오차입니다.
- 초록 선: 통신 링크(드론끼리, 드론과 기지).
- 회색 팔면체: 목표물 정답 위치(교수자 확인용, 체크박스로 끌 수 있음). 보고에 성공하면 초록색이 됩니다.
- 흰 선과 흰 점: 에이전트가 `debug()`로 보낸 경로·목표점입니다.

## 4. 센서

에이전트에게는 카메라 영상을 주지 않습니다. 뷰어의 1인칭 화면은 사람이 보는 용도입니다. 사양은 실제 제품 자료를 기준으로 잡았고, 숫자는 모두 `cavesim/config.py`에 있습니다. 센서는 기체에 고정돼 있어서, 드론이 가속하려고 기울면(최대 25°) LiDAR와 거리센서도 같이 기울어집니다. 각 센서를 어떻게 모델링했고 실측 데이터로 어떻게 보정했는지는 [센서 문서](docs/sensors.md)에 있습니다.

| 센서 | 기준 | 주요 사양 | `Observation` 필드 |
|---|---|---|---|
| 3D LiDAR | Ouster OS0-32 (DARPA SubT 우승팀 CERBERUS 드론 탑재 기종) | 32채널, 수직 ±45°, 방위 512칸, 10 Hz, 최소 0.3 m. 거리 잡음 1~2 cm(15 m 넘으면 5 cm). 멀수록 반사가 빠짐. 실제처럼 열마다 차례로 쏴서 움직이면 스캔이 일그러짐(모션 왜곡). 바닥 가까이 날면 로터가 날린 먼지가 가짜 점을 만듦 | `lidar`, `lidar_ranges`, `lidar_dirs`, `lidar_t`(빔별 측정 시각) |
| IMU | ADIS16448 (RotorS/Gazebo 기본값) | 240 Hz. 백색잡음, 켜질 때 생기는 바이어스, 천천히 변하는 바이어스, 로터 진동(실측 비행 데이터로 보정), 스케일·정렬 오차, 양자화. 가속도계는 중력을 포함한 비력을 잼 | `imu` (틱마다 24개 샘플) |
| 하방 거리센서 | Benewake TFmini Plus | 0.1~12 m, 잡음 3 cm(5 m 넘으면 거리의 약 0.6%) | `range_down` |
| 기압계 | BMP388급 | 이륙 지점 기준 고도, 잡음 0.1 m + 시간에 따라 쌓이는 드리프트 | `baro_alt` |
| 자세 | 비행제어기 추정값 | 롤·피치, 잡음 0.3° 정도 | `roll`, `pitch` |
| 오도메트리 | 기체 내장 LiDAR-관성 오도메트리(LIO) 출력을 흉내 낸 값 | 이동 거리와 시간에 따라 위치와 방향 오차가 쌓임. `--odom off`면 위치와 속도를 주지 않음 | `pos`, `vel`, `yaw` |

LiDAR 점을 오도메트리 좌표로 옮길 때는 롤·피치까지 반영해야 합니다. `cavesim.api.body_to_odom(obs, obs.lidar)`를 쓰면 됩니다. 이 함수는 스캔 전체가 마지막 순간의 자세에서 찍혔다고 가정합니다. 빠르게 움직이거나 돌 때 더 정확하게 하려면 `obs.lidar_t`와 `obs.imu`로 빔마다 자세를 보정하세요(deskew).

오도메트리도 매끈하고 곧은 터널처럼 벽이 위치를 잡아 주지 못하는 방향으로는 더 크게 흘러갑니다(실제 LIO의 퇴화 현상).

`--odom off`로 실행하면 IMU와 LiDAR만으로 위치를 직접 추정해야 합니다. 상위 과제나 가산점 과제로 쓸 수 있습니다.

`os0-32` LiDAR는 드론 1대당 스캔 한 번에 약 20 ms가 걸려서, 드론 3대면 실시간보다 약간 빠른 정도가 한계입니다. 느린 PC나 반복 실험에는 `--lidar lite`를 쓰세요.

## 5. 규칙

- **임무 시간** 600초, **배터리**는 제자리 비행 기준 480초입니다. 빨리 날수록 조금 더 빨리 닳습니다.
- **GPS는 야외에서만**: 머리 위가 하늘로 트여 있을 때만 `obs.gps`에 GNSS 위치(오도메트리 좌표계)가 들어오고, 동굴 안에서는 `None`입니다. 오차는 천천히 떠돌며(수평 약 1 m, 수직 약 2 m, 상관시간 30초) 실제 위치는 주지 않습니다. 나머지는 아래 센서 값과 목표물 탐지기, 통신 메시지입니다.
- **충돌**: 부딪히면 튕겨 나가고(반발계수 0.1), 기체가 기울어진 채 부딪히면 그 충격으로 더 기울어집니다. 기체는 반지름 0.2 m 원판(암+프롭 가드)으로 보고, 벽에 가장 가까운 테두리 점이 받는 충격량에서 각속도 변화를 계산합니다. 수평 상태로 수직 벽을 스치면 튕기기만 하고, 기울어진 채나 테두리로 맞으면 넘어갈 듯 기웁니다. 75°를 넘게 기울면 뒤집혀 추락하고, 2 m/s보다 빠르게 박으면 기체가 부서져 추락합니다(`DroneParams.crash_speed`). 프롭 가드를 끄면(`prop_guards=False`) 옆면에 0.3 m/s만 넘게 부딪혀도 프로펠러가 부러져 추락합니다. 충돌 횟수와 가장 센 충돌 속도는 점수표(`collisions`, `worst_hit_ms`)에 남습니다.
- **통신**: 거리 25 m 이내이면서 시야가 트여 있어야 합니다. 기지(원점)도 같은 조건입니다. 메시지는 다음 틱에 도착합니다.
- **보고**: `Command.reports`로 보고하며, 그 순간 기지와 직접 통신이 돼야 받아들여집니다. 위치는 오도메트리 좌표로 보내고, 정답에서 5 m 안이고 종류가 같으면 인정됩니다. 보고 횟수는 목표물 수의 2배로 제한됩니다.
- **귀환**: 임무가 끝났을 때 기지에서 수평 3 m 안에 착륙해 있으면 귀환으로 칩니다.
- **점수** = 목표물 10점 × 개수 + 귀환 5점 × 대수 + 탐사율 × 20

## 6. 동굴 지형과 공기

동굴 천장에는 종유석, 바닥에는 석순이 있고 넓은 방에는 둘이 이어진 석주도 있습니다. 모두 실제 충돌 형상이라 벽과 똑같이 부딪히고 LiDAR에도 잡힙니다. 끝과 반대편 면 사이에는 항상 0.9 m 이상 공간을 남겨서 막힌 통로는 없지만, 그 사이를 지나려면 속도를 줄이고 높이를 맞춰야 합니다.

벽 가까이에서는 공기도 드론을 흔듭니다. 프로펠러 바람이 바위에 부딪혀 되돌아오기 때문입니다.

| 효과 | 내용 | `default` 기준 크기 |
|---|---|---|
| 동굴 기류 | 어디서나 부는 약한 돌풍 | 0.25 m/s² |
| 벽 난류 | 벽에서 1.2 m 안으로 들어가면 돌풍이 커짐 | 벽에 닿기 직전 최대 1.75 m/s² |
| 천장 효과 | 천장에서 0.8 m 안이면 천장 쪽으로 빨려 올라감 | 최대 중력의 35% |
| 지면 효과 | 바닥에서 0.6 m 안이면 양력이 늘어남 | 최대 중력의 15% |

비행제어기는 명령한 속도를 지키려고 하지만 교란이 생긴 뒤에야 바로잡습니다. 그래서 벽이나 종유석에 바짝 붙어 빠르게 날면 밀려서 부딪힐 수 있습니다. 장애물과 얼마나 떨어져서, 얼마나 빠르게 날지는 팀이 정해야 합니다. 에이전트는 교란 값을 직접 받지 못하고 IMU와 속도 추정으로만 알아챌 수 있습니다.

`--aero off`는 교란을 모두 끄고, `--aero hard`는 더 세게 합니다. 기본 에이전트(`agents.explorer`)는 `hard`에서 대부분 추락합니다. 값은 `cavesim/config.py`의 `AeroParams`에 있습니다.

## 7. 에이전트 작성

`agents/template.py`를 복사해서 시작합니다.

```python
from cavesim.api import Agent, Command

class MyAgent(Agent):
    def step(self, obs):
        # obs.pos, obs.yaw  : 추정 위치·방향 (오도메트리 좌표)
        # obs.roll, pitch   : 기체 기울기
        # obs.lidar         : (N,3) 장애물 점, 기체 좌표 (body_to_odom으로 변환)
        # obs.imu           : (24,7) IMU 원시 샘플
        # obs.detections    : 시야에 들어온 목표물
        # obs.inbox         : 받은 메시지
        return Command(vel=(1.0, 0, 0), yaw_rate=0.0)

Agent = MyAgent
```

```
python -m cavesim.run --agent agents.my_agent
```

에이전트가 받는 값(`Observation`)과 보낼 수 있는 명령(`Command`)은 모두 `cavesim/api.py`에 정의돼 있습니다. 시뮬레이터에서 학생이 읽어야 하는 파일은 이것 하나입니다.

여러 번 돌려 성능을 비교할 때는 뷰어 없이 Python에서 바로 호출합니다.

```python
from cavesim.sim import run_mission
from agents.explorer import Agent
print(run_mission("maps/medium_1", Agent, n_drones=3, odom="hard", seed=1))
```

## 8. 폴더 구조

```
cavesim/        시뮬레이터 (학생은 수정하지 않음)
  api.py        Observation / Command / Agent 정의
  sim.py        물리, 공기 교란, 통신, 채점
  sensors.py    센서 모델 (LiDAR, IMU, 거리센서, 기압계)
  cavegen.py    동굴 맵 생성기 (종유석·석순 포함)
  config.py     모든 상수 (속도 한계, 센서 사양 등)
  run.py        실행기 + 뷰어 서버
  check.py      설치 확인
agents/         에이전트 (학생 작업 공간)
  planner.py    데모 에이전트 vDEMO: LiDAR 지도 + A* 경로 계획 (읽기만, 복사 금지)
  lio.py        vDEMO의 위치 보정 (지도에 스캔 맞추기)
  manual.py     키보드 조종 + 비행 기록 (1단계)
  waypoints.py  비행 기록 -> 경유점 목록 (2단계)
  pid_follower.py  경유점 PID 추종 뼈대, TODO를 채움 (2단계)
  template.py   새 에이전트 시작점 (3단계)
  explorer.py   기본 에이전트: 반응형 탐사 + breadcrumb 귀환
docs/           학생 가이드, 센서 문서
viewer/         Three.js 뷰어
maps/           생성된 맵 (truth.json은 채점용 정답)
runs/           비행 기록과 PID 로그가 쌓이는 곳 (git에 올라가지 않음)
tests/          자동 테스트 (pytest)
```

## 9. 문제 해결

| 증상 | 원인과 해결 |
|---|---|
| `pip install pybullet`이 컴파일 오류로 실패 | PyPI에는 Windows용 PyBullet이 없습니다. pip 대신 1장의 conda 방식으로 설치하세요. |
| `mamba env create`가 파일을 못 찾음 | 경로에 한글이 있습니다. 영문 경로(예: `C:\work`)로 옮기세요. |
| `conda env create`가 `conda-launchers` 관련 오류로 실패 | conda 26.x의 버그입니다. `mamba env create`를 쓰세요. 설치 스크립트는 이미 mamba를 씁니다. |
| Python이 아무 메시지 없이 종료됨 (Windows 오류 코드 `0xC06D007F`) | numpy가 MKL 2026.x를 쓰면 일부 PC에서 행렬 곱셈 중에 죽습니다. `environment.yml`이 OpenBLAS로 고정해 두었으니 `mamba env update -n cave-drone -f environment.yml -y`로 다시 맞추세요. |
| 뷰어가 "연결 끊김" | 실행기(`python -m cavesim.run`)가 꺼졌습니다. 터미널의 오류를 확인하세요. |
| 드론이 모델이 아니라 색 공으로 보임 | `drone_3d_model/drone.glb`가 있는지 확인하세요. [3-4](#3-4-드론-3d-모델)를 보세요. |
| 뷰어 시간이 실제 시간보다 느리게 감 | 에이전트 계산이 0.1 s 안에 끝나지 않으면 시뮬레이션이 그만큼 느려집니다. vDEMO는 2~3배 느립니다. `--headless`로 돌린 뒤 뷰어 아래 리플레이를 4×, 16×로 보거나, 내 에이전트의 `step()`을 가볍게 만드세요. |
| 동굴 벽이 너무 어둡거나 밝음 | 뷰어 주소 끝에 `&light=N`을 붙여 조명 배율을 바꿉니다(기본 5). |
| 키보드로 드론이 안 움직임 | 뷰어 창을 한 번 클릭해 키 입력을 받게 하세요. `agents.manual`로 실행했는지도 확인하세요. 다른 에이전트는 키를 무시합니다. |
| 포트 8000 또는 8765가 사용 중 | `--http-port 8001 --ws-port 8766`처럼 다른 포트를 지정하세요. |
