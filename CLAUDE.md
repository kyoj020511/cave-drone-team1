# 프로젝트 규칙 (cave-drone-sim 텀 프로젝트, 혼자 진행)

## 과제
- rescue_easy 맵, 드론 1대. 생존자를 찾아 보고하고 기지로 돌아와 착륙.
- 목표: 시드 0,1,2 모두 성공하면서 랩 타임 단축. 기준은 가장 느린 시드.
- 채점은 숨긴 시드로 하므로 특정 시드에만 맞추지 않는다.

## 금지
- cavesim/ 폴더 수정
- README.md 수정
- agents/planner.py, agents/lio.py 코드 복사 (읽고 참고만 가능)
- maps/*/truth.json 읽기
- 생존자·통로 좌표 하드코딩, 특정 시드 전용 분기
- 최종 에이전트에서 녹화 경로 사용 (가이드: 2단계부터는 지도로만 비행)

## 파일
- 최종 에이전트: agents/team1_nav.py
- 제어 모듈: agents/team1_control.py (Pure Pursuit, 제동 거리 속도)
- 지도: agents/team1_map.py
- 인터페이스: cavesim/api.py, 규칙: docs/student_guide.md

## 검증
- eval_seeds.py로 시드 0,1,2를 headless로 실행.
- 개발 중에는 lite LiDAR, 최종 확인만 기본 LiDAR.
- 시뮬레이션 1개당 메모리 약 0.7 GB. 남은 메모리를 보고 동시에 돌릴 수 있는 만큼만
  돌리고 나머지는 순서대로.
- 변경은 한 번에 하나씩. 전후 결과(성공 여부, 시드별 랩 타임, 충돌 수)를 표로 보고.
- 결과가 나빠지면 커밋하지 않고 원인을 설명.

## 작업 방식
- 단계가 끝날 때마다 git 커밋.
- 검증 안 된 작업 중 버전도 work 브랜치에 "WIP: <무엇> 작업 중, 통과 기준 미달" 형태로
  커밋하고 push해서 백업. main에는 push하지 않음.
- 바꾼 부분이 왜 랩 타임을 줄이는지 짧게 설명.
- 다음 단계로 넘어가기 전에 사용자 확인을 받음.
