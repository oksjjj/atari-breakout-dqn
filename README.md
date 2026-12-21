# Atari Breakout DQN

Gymnasium과 ALE로 게임을 실행하고 PyTorch로 DQN을 직접 학습합니다. 게임 파일과 학습 결과는 저장소에 포함하지 않습니다.

## 1. 설치

Python 3.12 기준입니다. macOS는 Apple Silicon용 arm64 Python을 사용하세요.

```bash
git clone https://github.com/oksjjj/atari-breakout-dqn.git
cd atari-breakout-dqn
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell에서는 아래 두 줄로 가상환경을 만들고 활성화합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**NVIDIA GPU**를 사용한다면 먼저 [PyTorch 설치 페이지](https://pytorch.org/get-started/locally/)에서 운영체제, Pip, Python, 드라이버가 지원하는 CUDA 버전을 선택하고 표시된 설치 명령을 가상환경에서 실행하세요. 맥북은 바로 다음 단계로 진행합니다.

이후 실행 예시는 Apple Silicon Mac의 MPS 기준입니다. CUDA 서버에서는 장치 지정의 `mps`를 `cuda`로 바꾸세요.

```bash
python -m pip install -r requirements.txt
python -c "from dqn import device_for; print(device_for('mps'))"
python -m unittest -v
```

장치를 지정하지 않을 때 자동 선택 순서는 CUDA → MPS → CPU입니다. 테스트는 자동으로 선택한 장치에서 실제 게임 화면으로 역전파와 가중치 변경을 확인합니다. MPS를 사용할 수 없다는 오류가 발생하면 아래 명령으로 설치 상태를 확인하세요.

```bash
python -c "import torch,platform; print(platform.machine(), torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.backends.mps.is_available())"
```

## 2. 학습 (Train)

전체 실행 순서는 **학습 전 무작위 플레이 관찰 → 학습 환경 점검 → DQN 학습 → 학습된 모델 평가**입니다.

`train.py`는 DQN의 가중치를 학습하고 저장하는 코드이고, `evaluate.py`는 저장된 가중치로 게임을 플레이하여 성능을 확인하는 코드입니다. 학습과 평가는 별도로 실행합니다.

### 2.1. 학습 전 무작위 플레이 관찰 (선택)

학습하기 전에 게임이 어떤 방식으로 진행되는지 확인합니다. 가중치를 지정하지 않으면 게임 시작 및 생명을 잃은 직후의 강제 FIRE를 제외하고 무작위로 행동을 선택합니다. 이 과정에서는 학습하지 않습니다.

```bash
python evaluate.py --device mps --episodes 1 --render
```

기본적으로 첫 번째 생명을 잃으면 플레이를 종료합니다. 생명이 모두 소진되어 전체 게임이 끝날 때까지 관찰하려면 `--full-game`을 추가합니다. 화면이 없는 서버에서는 `--render`를 생략하세요.

### 2.2. 짧은 학습으로 동작 점검 (선택)

200스텝만 실행하고 64스텝부터 가중치 업데이트를 시작하여 학습 코드가 정상적으로 작동하는지 확인합니다. 점수 향상을 판단하기에는 너무 짧은 실행입니다. 100스텝과 200스텝의 가중치도 저장하여 일괄 평가 기능을 점검할 수 있습니다.

```bash
python train.py --device mps --steps 200 --warmup 64 --capacity 100 --save-interval 100
```

### 2.3. 본 학습

```bash
python train.py --device mps
```

기본 설정으로 1천만 스텝 동안 **생명 1개 기준**으로 학습합니다. 짧은 동작 점검과는 별개의 실행이며, 새로운 모델을 학습합니다.

- 첫 번째 생명을 잃으면 남은 생명과 관계없이 해당 에피소드를 종료하고 새 게임을 시작합니다. 따라서 다음 에피소드에는 이전 게임의 벽돌 상태가 이어지지 않습니다.
- 생명 손실은 Replay Buffer에서 terminal 전이로 기록합니다. 해당 전이의 TD 목표에는 다음 상태의 Q값을 더하지 않습니다.
- 에피소드 점수는 첫 생명 손실까지 얻은 점수입니다. 실제 게임 화면의 생명 수(5개)는 변경하지 않습니다.
- 게임 자체의 종료나 시간 제한도 에피소드를 종료합니다. 시간 제한만 발생한 경우에는 미래 보상을 유지합니다.

기존 생명 5개 기준으로 학습하려면 다음과 같이 실행합니다.

```bash
python train.py --device mps --full-game
```

`--single-life`는 기본 학습 모드를 명시할 때 사용할 수 있습니다. 학습 시작 로그의 `mode=single_life` 또는 `mode=full_game`과 TensorBoard의 config에서 학습 기준을 확인할 수 있습니다.

**좌우 이동 비용**

기본적으로 벽돌을 깨서 높은 점수를 얻되 불필요한 좌우 이동을 줄이도록 학습합니다. 기존 DQN처럼 게임 보상을 `-1`, `0`, `1`로 clipping한 뒤, LEFT 또는 RIGHT 이동 명령을 선택한 경우에만 현재 이동 비용을 차감합니다. 학습 초반부터 이동 비용을 적용하면 공을 받는 방법을 배우기도 전에 움직이지 않는 행동을 선호할 수 있으므로, 먼저 게임 점수를 높이는 방법을 학습하도록 비용을 단계적으로 적용합니다.

```text
학습 보상 = sign(게임 reward) - 이동 비용 × 이동 여부(0 또는 1)
```

다음은 기본 이동 비용 증가 일정입니다. 스텝은 이번 학습 실행에서 행동을 선택한 횟수이며, Replay Buffer의 warmup과는 별도입니다.

| 학습 스텝 | 이동 비용 |
| ---: | ---: |
| 처음 1,000,000스텝 | 0 |
| 1,500,000스텝 | 0.0025 |
| 2,000,000스텝 이후 | 0.005 |

비용은 1,000,000스텝을 넘긴 시점부터 1,000,000스텝에 걸쳐 선형으로 증가합니다. 최대 비용에 도달한 이후의 학습 보상 예시는 다음과 같습니다.

| 행동 | 게임 reward | 학습 보상 (이동 비용 0.005일 때) |
| --- | ---: | ---: |
| NOOP 또는 FIRE | 0 | 0 |
| 좌우 이동 | 0 | -0.005 |
| NOOP 또는 FIRE | 양수 | 1 |
| 좌우 이동 | 양수 | 0.995 |

이동 비용은 실제 발판의 픽셀 이동 거리가 아니라 **좌우 이동 명령을 선택한 횟수**에 적용됩니다. 한 명령은 기존과 동일하게 4프레임 동안 반복합니다. 게임 점수 및 평가 점수에는 이동 비용을 적용하지 않습니다.

다음 명령은 기본 이동 비용 증가 일정을 명시하여 학습합니다. 각 옵션을 변경하여 실험할 수 있습니다.

```bash
python train.py --device mps --movement-penalty 0.005 --movement-penalty-start 1000000 --movement-penalty-ramp-steps 1000000
```

- `--movement-penalty`: 최대 이동 비용 (기본값: 0.005).
- `--movement-penalty-start`: 이동 비용 없이 학습하는 초기 스텝 수 (기본값: 1,000,000).
- `--movement-penalty-ramp-steps`: 비용을 최대값까지 선형으로 증가시키는 기간 (기본값: 1,000,000). 0이면 초기 구간 직후 최대 비용을 적용합니다.

초기 구간 안에서 학습을 종료하면 이동 비용이 적용되지 않습니다. Replay Buffer에는 각 전이를 수집할 당시의 이동 비용으로 계산한 보상을 저장합니다.

이동 비용 없이 기존 DQN 보상으로 비교 학습하려면 다음과 같이 실행합니다.

```bash
python train.py --device mps --movement-penalty 0
```

비용이 너무 크면 에이전트가 공을 받기 위한 이동마저 피할 수 있습니다. 기본값은 실험용 초기 설정이며, 같은 생명 조건과 평가 seed를 사용해 점수와 이동 비율을 함께 비교하여 비용을 조절합니다.

공통 학습 로직은 다음과 같습니다.

- ε-greedy 정책으로 행동을 선택하고, 전이를 Replay Buffer에 저장합니다.
- warmup 스텝에 도달하면 4스텝마다 Replay Buffer에서 데이터를 추출하여 DQN의 가중치를 업데이트합니다.
- 실행을 시작할 때 출력되는 `run=runs/...` 경로에 학습 로그와 가중치를 저장합니다.
- 기본 100,000스텝마다 해당 시점의 가중치를 `checkpoints/`에 별도 파일로 보존하고 `latest.pt`도 갱신합니다. 마지막 스텝에 도달하면 저장 주기와 관계없이 저장합니다.


저장 구조의 예시는 다음과 같습니다.

```text
runs/RUN_ID/
├── checkpoints/
│   ├── step_00100000.pt
│   ├── step_00200000.pt
│   ├── ...
│   └── step_10000000.pt
├── latest.pt
└── TensorBoard 로그 파일
```

`latest.pt`는 가장 최근에 저장된 가중치이고, `checkpoints/`에는 이전 학습 단계의 가중치도 남습니다. 여기서 스텝은 에피소드 수가 아니라 환경에서 행동을 선택한 횟수입니다. `--save-interval`로 저장 주기를 변경할 수 있습니다.

```bash
python train.py --device mps --save-interval 50000
```

기본 1천만 스텝과 저장 주기 10만 스텝으로 학습하면 스텝별 가중치 100개와 최신 가중치 1개가 저장됩니다. 가중치 파일 한 개는 약 6.5 MiB이므로, 기본 설정의 가중치 저장 공간은 약 650~660 MiB입니다. 저장 주기를 짧게 설정할수록 필요한 저장 공간이 증가합니다.

학습이 끝났다고 해서 평가가 자동으로 실행되지는 않습니다. 저장된 `latest.pt`를 이용해 3절의 평가 명령을 별도로 실행합니다.

CUDA 서버에서는 `--device cuda`, CPU에서는 `--device cpu`를 사용하세요. 장치 옵션을 생략하거나 `--device auto`를 사용하면 자동으로 선택합니다. 장치를 직접 지정했는데 사용할 수 없는 경우 오류가 발생합니다.

### 2.4. 학습 과정 모니터링

다른 터미널에서 같은 가상환경을 활성화하고 아래 명령을 실행한 뒤 [TensorBoard](http://localhost:6006)를 엽니다.

```bash
tensorboard --logdir runs
```

에피소드별 원점수, 최근 최대 100에피소드 평균, 에피소드 길이, 손실, 선택 행동의 평균 Q값, 탐색률, 초당 스텝 수를 기록합니다. 현재 적용 중인 이동 비용은 `train/movement_penalty`와 학습 진행 로그에서 확인할 수 있습니다. 이동 비용이 적용된 학습 보상은 `episode/learning_reward`, 이동 명령 횟수는 `episode/moves`, 전체 행동 중 이동 명령 비율은 `episode/move_ratio`로 구분하여 기록합니다. 에피소드 지표는 첫 에피소드가 끝난 뒤 표시됩니다. 생명 1개 학습과 전체 게임 학습의 에피소드 점수는 직접 비교하지 않습니다. 학습 중 게임 점수에는 ε-greedy 탐색의 영향도 포함되므로, 학습된 모델의 성능은 평가 단계에서 별도로 확인합니다.

## 3. 학습된 모델 평가 (Evaluate)

### 3.1. 저장된 가중치로 평가

평가할 학습 실행의 시작 로그에서 `run=runs/...` 경로를 확인하고, 아래 명령의 `runs/RUN_ID` 부분을 해당 경로로 바꾸세요. 본 학습 모델을 평가하려면 동작 점검이 아닌 본 학습의 경로를 사용합니다.

```bash
python evaluate.py --device mps --weights runs/RUN_ID/latest.pt --episodes 1 --render
```

- `latest.pt`에 저장된 DQN의 가중치를 불러옵니다.
- 게임 시작 및 생명을 잃은 직후에는 FIRE를 실행하고, 그 외에는 Q값이 가장 높은 행동을 선택합니다.
- 에피소드별 원점수, 이동 명령 횟수와 비율, 전체 평균 점수와 평균 이동 지표를 출력합니다.
- `--render` 옵션으로 실제 게임 화면을 관찰합니다. 학습과 동일하게 화면 출력 여부와 관계없이 생명 1개 평가가 기본입니다.
- 평가 과정에서는 가중치를 업데이트하지 않습니다.


화면 출력 여부와 관계없이 생명 1개 평가가 기본이며, 첫 번째 생명 손실 시 에피소드를 종료합니다.

| 실행 옵션 | 평가 종료 조건 |
| --- | --- |
| `--render` | 첫 번째 생명 손실, 게임 종료 또는 시간 제한 (화면 출력) |
| 렌더링 없음 | 첫 번째 생명 손실, 게임 종료 또는 시간 제한 |
| `--single-life` | 생명 1개 평가를 명시 (기본값) |
| `--full-game` | 게임 종료(모든 생명 손실 등) 또는 시간 제한 (렌더링 여부 무관) |

기본 학습 모드인 생명 1개 학습의 성능을 측정하려면 화면 출력 없이 다음과 같이 실행합니다.

```bash
python evaluate.py --device mps --weights runs/RUN_ID/latest.pt --episodes 10
```

기존 전체 게임 학습 결과와 비교하려면 `--full-game`을 지정합니다. 화면을 관찰할 때에도 같은 옵션을 사용합니다.

```bash
python evaluate.py --device mps --weights runs/RUN_ID/latest.pt --episodes 10 --full-game
```

평가에서는 게임 자체의 생명 수나 학습 환경을 바꾸지 않습니다. 생명 1개 평가의 경우 화면에 남은 생명이 표시되더라도 첫 손실 시점에 에피소드를 종료하며, 전체 게임 점수와 생명 1개 점수는 직접 비교하지 않습니다.

**학습이 완전히 종료될 때까지 기다릴 필요는 없습니다.** 첫 `latest.pt`가 저장된 이후에는 학습 중에도 다른 터미널에서 평가를 실행할 수 있습니다. 평가를 시작할 때 불러온 가중치로 해당 평가를 수행합니다.

학습 전 무작위 정책과 생명 1개 기준의 점수를 비교하려면 아래 명령으로 동일한 기본 평가 seed와 에피소드 수를 사용합니다. 전체 게임 점수를 비교하려면 양쪽 평가에 `--full-game`을 지정합니다.

```bash
python evaluate.py --device mps --episodes 10
```

### 3.2. 학습 스텝별 가중치 일괄 평가

중간에 저장한 가중치를 모두 평가하면 학습량에 따른 게임 실력의 변화를 확인할 수 있습니다. 특정 시점의 플레이만 관찰하려면 3.1의 `--weights`에 해당 스텝 파일을 지정합니다.

```bash
python evaluate.py --device mps --weights runs/RUN_ID/checkpoints/step_00100000.pt --episodes 1 --render
```

다음 명령은 모든 스텝별 가중치를 스텝 순서로 불러와 각각 10개의 에피소드를 평가합니다. 모든 모델에 동일한 평가 seed를 적용하고 가중치는 변경하지 않습니다. 일괄 평가를 시작할 때 저장되어 있는 가중치만 평가하며, 이후 학습 중 새로 저장된 가중치를 포함하려면 다시 실행합니다.

```bash
python evaluate.py --device mps --checkpoints runs/RUN_ID/checkpoints --episodes 10 --seed 1000
```

일괄 평가에는 화면 출력이 필요하지 않아 `--render`를 생략합니다. 위 명령은 생명 1개 기준의 학습 성능을 비교합니다. 기존 전체 게임 학습 결과를 비교하려면 `--full-game`을 지정하세요. 가중치 100개를 평가하면 총 1,000개의 에피소드가 실행되므로 시간이 걸릴 수 있습니다. 짧은 동작 점검의 가중치나 `--episodes 1`로 먼저 확인할 수 있습니다.

평가 결과는 실행마다 별도 디렉터리에 저장되며, 평가 종료 조건별로 경로를 구분합니다.

- `runs/RUN_ID/evaluation/full_game/EVAL_ID/checkpoint_scores.csv`: 전체 게임 평가 결과.
- `runs/RUN_ID/evaluation/single_life/EVAL_ID/checkpoint_scores.csv`: 생명 1개 평가 결과.
- CSV에는 학습 스텝, 가중치 경로, 평가 seed와 에피소드 수, 평가 모드(`evaluation_mode`), 평균 점수, 표준편차, 최저 및 최고 점수, 평균 이동 명령 횟수(`mean_moves`), 평균 에피소드 길이(`mean_length`), 에피소드별 이동 명령 비율의 평균(`mean_move_ratio`)을 저장합니다.
- 같은 디렉터리의 TensorBoard 로그: `eval/mean_score`, `eval/std_score`, `eval/min_score`, `eval/max_score`, `eval/mean_moves`, `eval/mean_length`, `eval/mean_move_ratio`를 학습 스텝별로 기록합니다.

```bash
tensorboard --logdir runs/RUN_ID/evaluation/single_life
```

전체 게임 평가 기록을 보려면 TensorBoard 경로의 `single_life`를 `full_game`으로 변경하세요. 이전 버전의 전체 게임 평가 결과는 기존 `evaluation/EVAL_ID/`에 그대로 남습니다.

TensorBoard에서 `eval/mean_score`를 선택하면 가중치를 저장한 각 학습 스텝에서 평가한 평균 게임 점수의 변화를 그래프로 확인할 수 있습니다. 평균 점수가 높고 `eval/mean_move_ratio`가 낮은 체크포인트를 비교하면 불필요한 이동이 감소했는지 판단할 수 있습니다. 짧게 생존하여 이동 횟수가 줄어든 경우를 구분하려면 에피소드 길이와 비율도 함께 확인합니다. 단, 평균 점수가 높다고 해서 항상 이후 스텝에서도 성능이 향상되는 것은 아닙니다.

### 3.3. 저장된 가중치에서 새 학습 시작 (선택)

평가와 달리, 다음 명령은 기존 가중치를 초기값으로 사용하여 새로운 학습을 시작합니다.

```bash
python train.py --device mps --weights runs/RUN_ID/latest.pt
```

옵티마이저, Replay Buffer, 탐색률과 스텝은 초기화됩니다. 이동 비용 증가 일정 역시 새 실행의 스텝을 기준으로 시작합니다. 이전 실행의 학습 상태 전체를 이어서 복원하는 것은 아닙니다. 생명 5개 기준으로 학습한 가중치도 새 생명 1개 학습의 초기값으로 사용할 수 있지만, 별도의 학습 실행으로 저장됩니다. 새 실행의 스텝별 가중치 파일명도 새 실행에서 진행한 스텝을 기준으로 저장합니다.

가중치는 CPU 형식으로 저장하므로 CUDA 서버에서 학습한 `latest.pt` 파일을 맥북으로 복사하여 MPS에서 평가하거나 새로 학습할 수 있습니다.

## 4. 코드 읽는 순서

1. dqn.py의 environment에서 4프레임마다 한 번 행동을 선택합니다. 최근 흑백 화면 4장을 쌓아 공의 움직임을 표현합니다. 반복 행동 확률은 0으로 설정합니다.
2. network는 4 × 84 × 84 입력을 합성곱 3개와 완전연결층 2개에 통과시켜 행동별 Q값을 출력합니다.
3. train.py에서 시작 시점에는 FIRE를 실행합니다. 기본 생명 1개 학습에서는 생명 손실이 terminal 전이가 되며 새 게임을 시작합니다. 전체 게임 학습에서는 생명을 잃은 직후 다음 공을 FIRE로 발사합니다. 나머지 시점에는 ε-greedy를 사용합니다. 처음 5만 스텝은 무작위로 탐색하고 이후 100만 스텝 동안 ε을 1에서 0.1까지 줄입니다.
4. Replay는 현재와 다음 프레임을 uint8로 저장합니다. 기본 10만 전이의 화면 데이터는 약 1.41 GB입니다. 메모리가 부족하면 --capacity 50000으로 줄일 수 있습니다.
5. train.py의 movement_penalty_at은 현재 스텝에 따라 이동 비용을 결정합니다. learning_reward는 게임 보상을 clipping한 뒤 좌우 이동을 선택했을 때만 해당 비용을 차감하고 Replay Buffer에는 이 값을 그대로 저장합니다. update는 이 학습 보상과 할인율 0.99로 TD 목표를 계산합니다. terminal 전이에서는 미래 Q값을 제외합니다. 4스텝마다 32개 전이를 뽑아 Huber 손실로 학습하며 Adam 학습률은 0.0001입니다. 1만 스텝마다 타깃 신경망을 동기화합니다. 기본 학습 길이는 행동 선택 기준 1천만 스텝입니다.

6. train.py의 save_weights에서 학습 스텝별 가중치 파일을 보존하고 latest.pt를 갱신합니다.
7. evaluate.py의 evaluate는 개별 모델을 평가하고, evaluate_checkpoints는 저장된 가중치를 스텝 순서로 평가하여 성능을 비교합니다.

