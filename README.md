# WAAM 최종 제출본

공개 모델 01~06에 하나의 공통 경로 생성·스케줄링 알고리즘을 적용했습니다. 학습 모델이나 체크포인트를 사용하지 않습니다.

- `01/`~`06/`에 공식 WAAM Validator 입력 파일 `config.yaml`, `target.stl`, `trajectory.csv`가 있습니다.
- 기존 제출 형식의 `trajectory.zip`에는 모델 05의 `trajectory.csv`가 들어 있습니다. 모델 05 폴더에도 같은 CSV가 있습니다.
- `src/`는 생성 코드, `tools/`는 Windows·Colab 공통 실행기입니다.
- [Colab 노트북](waam-submission-colab.ipynb)은 제출 코드와 공통 설정을 내장하며 공식 Validator v1.0.2를 사용합니다.
- `validation/`에는 ZIP에서 추출한 최종 궤적을 공식 Validator로 재채점한 보고서가 있습니다.

| 모델 | 공식 판정 | Makespan (초) | 생성 시간 (Windows, 초) | 전체 IoU |
|---|---|---:|---:|---:|
| 01 | PASS | 835.20 | 17.65 | 98.232% |
| 02 | PASS | 1,389.13 | 52.19 | 98.967% |
| 03 | PASS | 1,291.69 | 29.00 | 98.306% |
| 04 | PASS | 26,266.42 | 192.63 | 99.272% |
| 05 | PASS | 74,580.45 | 261.06 | 99.896% |
| 06 | PASS | 5,045.11 | 6.71 | 98.711% |

전체 모델에서 충돌 및 실패 층은 0건입니다. 생성 시간은 Windows의 논리 CPU 하나에서 측정했습니다. 이번 최종 구성의 Colab 시간은 별도로 실측하지 않았습니다.

## Windows에서 다시 생성

공식 Validator v1.0.2를 설치한 가상환경을 사용해 저장소 루트에서 아래 명령을 실행합니다. 검증기 소스 기준 커밋은 `256772344996ecc66c8a7cb44bcf72c7b70d3a79`입니다.

```powershell
& $validatorPython tools\benchmark_submission.py --scenarios . --output repro --solver-arg=--retime --solver-arg=--prefer-path-recipe --solver-arg=--pilot-first --solver-arg=--geometry-polish --solver-arg=--no-links
```

`$validatorPython`은 설치한 Validator 가상환경의 Python 실행 파일 경로입니다. 계산 예산을 사용하는 탐색 특성상 실행 환경에 따라 makespan이 달라질 수 있습니다.
