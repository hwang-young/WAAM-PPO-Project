# WAAM Validator Report

## Overall Result

**PASS**

- WAAM Validator version: 1.0.2

## Input Summary

- Directory: `./02`
- Trajectory rows: 3094
- Target watertight: True

## Schedule

- Makespan: 1389.13 s
- R1: completion 1389.13 s; Deposition 601.75 s; Travel 148.15 s; Wait 639.23 s
- R2: completion 1358.64 s; Deposition 583.92 s; Travel 127.51 s; Wait 647.21 s
- R3: completion 1371.72 s; Deposition 600.77 s; Travel 144.68 s; Wait 626.27 s

## Robot XY Reach

- Passed: True
- R1: max XY distance 1383.32 / 1500.00 mm; XY margin 116.68 mm; violating points 0
- R2: max XY distance 1396.92 / 1500.00 mm; XY margin 103.08 mm; violating points 0
- R3: max XY distance 1369.80 / 1500.00 mm; XY margin 130.20 mm; violating points 0

## Collision

- Arm Envelope events: 0
- Minimum Arm Envelope safety margin: 5.09 mm
- Arm centerline distance at worst case:
  255.09 mm
- Arm required centerline distance at worst case:
  250.00 mm
- TCP_RADIUS events: 0
- Minimum TCP distance: 255.09 mm

## Shape

- Target layer-integrated volume: 254007.549 mm³
- Deposited volume: 252187.690 mm³
- Intersection volume: 251784.093 mm³
- Underfill volume: 2223.457 mm³
- Overfill volume: 403.605 mm³
- Coverage: 99.12%
- Underfill: 0.88%
- Overfill: 0.16%
- IoU: 98.97%
- Failed layers: 0 / 8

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
