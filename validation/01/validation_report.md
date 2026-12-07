# WAAM Validator Report

## Overall Result

**PASS**

- WAAM Validator version: 1.0.2

## Input Summary

- Directory: `./01`
- Trajectory rows: 609
- Target watertight: True

## Schedule

- Makespan: 835.20 s
- R1: completion 835.20 s; Deposition 402.10 s; Travel 56.14 s; Wait 376.96 s
- R2: completion 773.00 s; Deposition 388.46 s; Travel 47.61 s; Wait 336.93 s
- R3: completion 698.18 s; Deposition 0.00 s; Travel 6.13 s; Wait 692.05 s

## Robot XY Reach

- Passed: True
- R1: max XY distance 1441.22 / 1500.00 mm; XY margin 58.78 mm; violating points 0
- R2: max XY distance 1475.03 / 1500.00 mm; XY margin 24.97 mm; violating points 0
- R3: max XY distance 500.00 / 1500.00 mm; XY margin 1000.00 mm; violating points 0

## Collision

- Arm Envelope events: 0
- Minimum Arm Envelope safety margin: 5.87 mm
- Arm centerline distance at worst case:
  255.87 mm
- Arm required centerline distance at worst case:
  250.00 mm
- TCP_RADIUS events: 0
- Minimum TCP distance: 255.87 mm

## Shape

- Target layer-integrated volume: 116840.445 mm³
- Deposited volume: 114907.793 mm³
- Intersection volume: 114840.461 mm³
- Underfill volume: 1999.972 mm³
- Overfill volume: 67.346 mm³
- Coverage: 98.29%
- Underfill: 1.71%
- Overfill: 0.06%
- IoU: 98.23%
- Failed layers: 0 / 6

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
