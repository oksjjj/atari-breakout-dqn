# Atari Breakout DQN

Mnih et al., [Human-level control through deep reinforcement learning (Nature, 2015)](https://doi.org/10.1038/nature14236)과 [공식 DQN 3.0 구현](https://github.com/google-deepmind/dqn)을 참고하여 PyTorch로 재구현한 Breakout DQN입니다. 사용자의 요청에 따라 optimizer는 Adam을 사용합니다. 게임 파일과 학습 결과는 저장소에 포함하지 않습니다.

공식 소스 실행 설정을 기준으로 학습 구조와 실험 조건을 맞추되, 최신 ALE/Gymnasium, OpenCV, PyTorch, Adam을 사용하므로 원본 Lua/Torch7/Xitari와 수치적으로 동일한 결과를 보장하지는 않습니다.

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

## 2. 학습 및 평가 조건

설정값은 `config.py`에서 관리합니다. 논문의 실험 방법과 저자가 공개한 `run_cpu`, `run_gpu`, `NeuralQLearner.lua`, `TransitionTable.lua`의 동작을 기준으로 작성했습니다.

| 항목 | 기본 설정 |
| --- | --- |
| 입력 | 84 × 84 흑백 프레임 4장 |
| 프레임 전처리 | 최근 RGB 프레임 2장 max pooling → 휘도 영상 → bilinear resize |
| Action repeat | 4 raw frames |
| Sticky actions | 0 |
| 행동 공간 | ALE의 최소 행동 집합 (FIRE 포함) |
| 시작 조건 | 첫 학습 시작은 NOOP 1회, 이후 학습상 종료/새 게임에서는 NOOP 1회 + 무작위 1~30회 |
| 학습상 terminal | 생명 손실 또는 실제 게임 종료 |
| 평가상 종료 | 전체 게임 종료 또는 평가 시간 제한 |
| 학습 보상 | [-1, 1] clipping |
| Discount factor | 0.99 |
| TD error clipping | [-1, 1] (Huber loss, beta=1) |
| Replay Buffer | 관측 프레임 1,000,000개 |
| Replay 샘플 버퍼 / Mini-batch | 512 / 32 |
| Warmup | 50,000스텝 |
| Epsilon | 1 → 0.1 (warmup 이후 1,000,000스텝 동안 선형 감소) |
| 학습 업데이트 | 4스텝마다 1회 |
| Target network 갱신 | 10,000스텝마다 |
| Optimizer | Adam (논문 원본은 centered RMSProp) |
| Adam learning rate | 0.0001 (기존 프로젝트 설정) |
| 학습 길이 | 50,000,000스텝 |
| 학습 중 검증 | 10,000스텝마다 10게임 평균, ε=0 |
| 체크포인트 저장 | latest.pt는 10,000스텝마다, 스텝별 보관은 125,000스텝마다 |
| 학습 seed | 1 |
| 최종 평가 | ε=0.05, 30게임, 게임당 최대 18,000 raw frames (약 5분) |

### 학습상 종료와 실제 게임 종료의 차이

- 중간에 생명을 잃으면 해당 전이의 TD 목표에 미래 Q값을 더하지 않습니다.
- 남은 생명으로 계속 플레이합니다. 점수와 벽돌을 초기화하지 않고, 다음 학습 상태에서는 이전 생명의 프레임 이력만 0으로 초기화합니다.
- NOOP 시작을 제외하면 FIRE, NOOP, LEFT, RIGHT 등의 행동을 모두 정책이 직접 선택합니다. FIRE를 강제로 실행시키거나 좌우 이동에 비용을 부과하지 않습니다.
- 학습 점수 로그는 생명이 모두 소진된 실제 게임 단위의 원점수입니다. 학습 보상은 Replay Buffer에서만 clipping합니다.
- 평가할 때는 중간 생명 손실로 종료하지 않습니다.

공식 실행 스크립트에서 학습 스텝은 관측 처리 횟수이며 terminal 관측도 포함합니다. 행동 하나는 최대 4개의 raw frame을 진행하므로 5천만 학습 스텝은 최대 약 2억 raw frames 규모입니다. 논문의 frame 표기와 구분하기 위해 이 저장소에서는 학습 스텝 단위를 사용합니다.

### Replay Buffer와 메모리

원본처럼 한 관측 프레임을 uint8로 한 번만 저장하고, 샘플링 시 연속된 4장씩 복원합니다. 다음 관측도 다음 슬롯에서 읽으므로 같은 프레임을 현재/다음 상태 배열에 두 번 저장하지 않습니다. terminal 관측은 도착 화면 복원에만 사용합니다.

100만 프레임의 영상 배열은 약 7.06 GB (6.57 GiB)이며 행동, 보상, 샘플 버퍼, 모델 등은 추가 메모리를 사용합니다. Replay Buffer는 CPU 메모리에 두고 샘플만 학습 장치로 전송합니다. Apple Silicon에서는 CPU와 MPS가 통합 메모리를 공유하므로 다른 앱의 메모리도 고려해야 합니다.

큰 버퍼는 보다 다양한 과거 경험을 재사용할 수 있지만 무조건 더 우수한 것은 아닙니다. 논문 비교를 위해 기본값은 100만 개로 유지하고, 메모리나 실험 목적에 따라 `--capacity 500000` 등으로 조절합니다.

## 3. 학습 (Train)

### 3.1. 학습 전 무작위 플레이 관찰 (선택)

```bash
python evaluate.py --device mps --episodes 1 --render
```

가중치를 지정하지 않으면 논문의 무작위 기준 정책처럼 raw frame 6개마다 무작위 행동을 선택합니다. 화면 없는 서버에서는 `--render`를 생략합니다.

### 3.2. 짧은 동작 점검 (선택)

```bash
python train.py --device mps --steps 200 --warmup 64 --capacity 100 --eval-interval 0 --save-interval 100
```

이 명령은 학습 코드와 저장 기능만 빠르게 검증합니다. 본 학습의 설정과는 다른 작은 실험이며 논문 성능을 판단할 수 없습니다.

### 3.3. 본 학습

```bash
python train.py --device mps
```

별도의 옵션 없이 실행하면 5천만 스텝, Adam, Replay Buffer 100만 개로 학습합니다. CUDA 서버의 경우 `--device cuda`를 사용합니다.

워밍업을 포함해 1만 스텝마다 타깃 네트워크를 동기화하고 latest.pt를 먼저 저장합니다. 별도 환경에서 ε=0으로 10게임을 평가한 뒤 평균 점수가 이전 최고 기록보다 높을 때만 best.pt를 갱신합니다. 워밍업 동안에는 가중치가 변하지 않아 점수가 반복될 수 있습니다. --eval-interval 0으로 검증을 끌 수 있고 --eval-steps를 지정하면 기존 행동 스텝 기준 검증(ε=0.05)을 사용합니다.

```text
runs/RUN_ID/
├── checkpoints/
│   ├── step_00125000.pt
│   ├── step_00250000.pt
│   └── ...
├── latest.pt
├── best.pt
└── TensorBoard 로그 파일
```

- `latest.pt`: 마지막으로 저장한 가중치.
- `checkpoints/`: 스텝별 가중치. 마지막 스텝도 항상 저장합니다.
- `best.pt`: 주기적 검증의 완료 게임 평균 점수가 가장 높은 시점의 가중치. 완료된 검증 게임이 있어야 생성됩니다.

기본값으로 학습하면 체크포인트 400개가 저장됩니다. 가중치 파일당 약 6.5 MiB이므로 약 2.6 GiB의 저장 공간이 필요합니다. `--save-interval`로 저장 주기를 조절할 수 있습니다.

### 3.4. 저장된 가중치에서 새로운 학습 시작 (선택)

```bash
python train.py --device mps --weights runs/RUN_ID/latest.pt
```

가중치만 불러옵니다. Adam 상태, Replay Buffer, 탐색률, 스텝 및 검증 기록은 초기화됩니다. 원본 실험 조건과 비교하려면 이전 버전의 가중치를 사용하지 않고 처음부터 학습합니다.

### 3.5. 학습 모니터링

```bash
tensorboard --logdir runs
```

[TensorBoard](http://localhost:6006)에서 게임 점수, 최근 100게임 평균, 손실, Q값, epsilon, 학습 속도를 확인합니다. 학습 중 별도의 검증 점수는 `validation/mean_score`에 기록합니다. 탐색하는 학습 중 점수와 검증 점수는 분리해서 해석합니다.

## 4. 최종 평가 (Evaluate)

### 4.1. 논문 조건으로 평가

```bash
python evaluate.py --device mps --weights runs/RUN_ID/best.pt
```

기본 30게임, ε=0.05, 게임당 최대 18,000 raw frames로 평가합니다. 전체 게임 점수는 원점수로 계산하며 학습 보상 clipping을 적용하지 않습니다. 각 게임은 무작위 NOOP 시작을 사용합니다.

학습 중에도 저장이 완료된 가중치를 평가할 수 있습니다. 마지막 가중치를 확인하려면 `latest.pt`를 사용하세요.

### 4.2. 실제 플레이 관찰

```bash
python evaluate.py --device mps --weights runs/RUN_ID/best.pt --episodes 1 --render
```

모델을 `--render`로 실행하면 `policy=conditional_epsilon_greedy`로 시작합니다. 평소에는 최대 Q값의 행동을 선택합니다(ε=0). 게임 시간으로 2초(120프레임, 30스텝) 동안 득점이 없으면 ε=0.1로 탐색합니다. 벽돌을 깨면 다음 행동부터 ε=0으로 돌아갑니다. 새 게임이나 생명 손실 시 무득점 시간을 초기화하며 재발사 대기는 제외합니다. 최대 Q값이 같은 행동이 여러 개면 그중 하나를 무작위로 선택합니다. 별도 실행하는 화면 없는 AI 평가는 ε=0.05를 유지합니다. AI 렌더링 중 생명을 잃고 게임이 계속되면 0.5초 대기 후 `FIRE`를 한 번 자동으로 선택합니다. 다음 스텝부터 다시 Greedy 정책을 따릅니다. 첫 발사는 모델이 결정하며 발판 위치와 점수는 에뮬레이터 상태를 유지합니다. 화면 없는 평가와 학습에는 딜레이가 없습니다.

특정 체크포인트를 관찰하려면 다음처럼 파일을 지정합니다.

```bash
python evaluate.py --device mps --weights runs/RUN_ID/checkpoints/step_00125000.pt --episodes 1 --render
```

### 4.3. 모든 체크포인트 성능 비교

```bash
python evaluate.py --device mps --checkpoints runs/RUN_ID/checkpoints --episodes 30 --seed 1000
```

체크포인트별로 동일한 평가 seed를 사용합니다. 결과는 평가 실행마다 별도 경로에 저장됩니다.

- `runs/RUN_ID/evaluation/EVAL_ID/checkpoint_scores.csv`: 스텝, 평균 점수, 표준편차, 최저/최고 점수 등.
- 동일 경로의 TensorBoard 로그: `eval/mean_score`, `eval/std_score`, `eval/min_score`, `eval/max_score`.

```bash
tensorboard --logdir runs/RUN_ID/evaluation/EVAL_ID
```

최고 평균 점수의 체크포인트를 찾을 수 있지만, 같은 평가 seed로 반복 선택한 최고 점수는 새로운 독립 seed로 재확인하는 것이 좋습니다. 이전 학습 및 평가 방식의 기록과는 직접 비교하지 않습니다.

### 4.4. 키보드로 직접 플레이

기존 가상환경에서는 `python -m pip install pygame-ce`를 한 번 실행하세요.

```bash
python evaluate.py --human --episodes 3
```

게임 창이 자동으로 열립니다. 좌우 방향키로 이동하고 스페이스바로 첫 공과 생명을 잃은 뒤의 공을 발사합니다. 한 게임은 모든 생명을 잃거나 18,000프레임에 도달하면 끝납니다. Esc 또는 창 닫기로 종료하면 완료한 게임만 평균에 포함합니다. 완료한 게임이 없으면 평균을 출력하지 않습니다.

모델 없이 CPU에서 실행하며 `--weights`, `--checkpoints`와 함께 사용할 수 없습니다. 매 실행마다 새 시드를 사용하며 `--seed`로 지정할 수 있습니다. 다음은 출력 예시입니다.

```text
device=cpu policy=human
episode=1 score=10
episode=2 score=20
episode=3 score=15
mean=15.00
```

## 5. 코드 읽는 순서

1. `config.py`에서 기본 실험 설정을 확인합니다.
2. `train.py`의 `train`을 처음부터 읽으면서 환경 생성, 가중치 초기화, ε-greedy 행동 선택, 전이 저장, TD 학습, 검증 및 가중치 저장 순서를 확인합니다.
3. `train.py`에서 호출하는 `dqn.py`의 `environment`, `DQNEnvironment`, `network`, `Replay`, `td_values`, `update`는 해당 호출 지점에서 참조합니다.
4. `evaluate.py`의 `evaluate`와 `play`에서 논문의 전체 게임 평가 조건과 가중치 사용 방식을 확인합니다.

## 6. 논문 원본과 다른 부분

- 원본은 Lua/Torch7/Xitari로 실행됐고, 본 프로젝트는 PyTorch/Gymnasium/ALE를 사용합니다. 같은 계산을 의도하더라도 resize 구현, 에뮬레이터 버전, 가중치 초기화, 난수와 장치별 수치 계산에는 차이가 있습니다.
- 사용자의 요청에 따라 centered RMSProp 대신 Adam(학습률 0.0001)을 사용합니다. Adam이 Breakout에서 반드시 더 높은 점수를 내는 것은 아니며 실제 비교 실험 전까지 우열을 단정할 수 없습니다.
- 공식 구현과 달리 학습 중 검증은 독립 환경에서 실행하여 학습 게임을 중단하지 않고, 동일한 검증 seed를 사용합니다. Replay 순환 저장에서는 덮어쓴 프레임을 참조하는 샘플을 제외합니다.
- 체크포인트 저장 형식, TensorBoard 기록, MPS 및 CUDA 장치 지원, 화면 관찰 시 0.5초 딜레이는 현재 프로젝트의 기능입니다.

참고: [논문 DOI](https://doi.org/10.1038/nature14236), [공식 DQN 코드](https://github.com/google-deepmind/dqn), [공식 Atari 환경 래퍼](https://github.com/google-deepmind/alewrap).
