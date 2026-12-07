# WAAM Validator Report

## Overall Result

**PASS**

- WAAM Validator version: 1.0.2

## Input Summary

- Directory: `./05`
- Trajectory rows: 414287
- Target watertight: True

## Schedule

- Makespan: 74580.45 s
- R1: completion 74580.45 s; Deposition 74422.53 s; Travel 127.71 s; Wait 30.21 s
- R2: completion 74580.30 s; Deposition 74416.19 s; Travel 89.18 s; Wait 74.93 s
- R3: completion 74580.33 s; Deposition 74426.50 s; Travel 89.38 s; Wait 64.45 s

## Robot XY Reach

- Passed: True
- R1: max XY distance 1296.43 / 1500.00 mm; XY margin 203.57 mm; violating points 0
- R2: max XY distance 1295.16 / 1500.00 mm; XY margin 204.84 mm; violating points 0
- R3: max XY distance 1297.01 / 1500.00 mm; XY margin 202.99 mm; violating points 0

## Collision

- Arm Envelope events: 0
- Minimum Arm Envelope safety margin: 119.31 mm
- Arm centerline distance at worst case:
  369.31 mm
- Arm required centerline distance at worst case:
  250.00 mm
- TCP_RADIUS events: 0
- Minimum TCP distance: 369.31 mm

## Shape

- Target layer-integrated volume: 31086145.215 mm³
- Deposited volume: 31082707.001 mm³
- Intersection volume: 31068302.174 mm³
- Underfill volume: 17844.988 mm³
- Overfill volume: 14404.867 mm³
- Coverage: 99.94%
- Underfill: 0.06%
- Overfill: 0.05%
- IoU: 99.90%
- Failed layers: 0 / 350

## Failure Reasons

None

## Warnings

None

## Validation Violations

These findings contribute to a normal `FAIL`; they do not mean that the pipeline ended with
the fatal status `ERROR`.

None

## Output Files

- `summary.json`
- `validation_report.md`
- `robot_metrics.csv`
- `collision_events.csv`
- `layer_metrics.csv`
- `run.log`
- `validation_inputs.json`

## Interpretation Limitations

본 검증기는 각 로봇을 폭이 고정된 Base–TCP 2D Capsule로 단순화하고, XY 평면상 Capsule 안전 여유와 TCP 허용 원 침범만을 로봇 간 충돌로 판단한다. 검사는 adaptive sample 기반이며 연속시간 swept collision을 보증하지 않는다. 실제 로봇 링크, 관절 자세, Z 방향 분리, 지그 및 환경 충돌은 반영하지 않는다. 형상 검증은 일정한 비드 폭과 layer 높이를 가정한 명목 기하 모델이며 열변형, 비드 형상 변화, 용융풀 거동 및 공정 불안정성을 예측하지 않는다.
