# Atari Breakout · DQN_Large

저장소 루트에서 학습과 평가를 실행합니다. CNN 채널은 64·128·128, FC 입력은 6,272, 출력은 512입니다. 기존 DQN_Large 가중치와 학습 상태를 그대로 사용할 수 있습니다.

## 기존 실행 옮기기

학습 중이면 Ctrl+C를 한 번 누르고 저장 완료 후 종료될 때까지 기다립니다. Git에서 제외된 `DQN_Large/runs`를 저장소 루트의 `runs`로 옮깁니다. 루트에 이미 `runs`가 있으면 그 안으로 각 실행 폴더만 옮기세요. 같은 이름의 폴더는 덮어쓰지 마세요. 기존 소형 DQN과 PPO의 저장 파일은 호환되지 않습니다.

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
python -c "from atari import device_for; print(device_for('mps'))"
python -m unittest -v
```

장치를 지정하지 않을 때 자동 선택 순서는 CUDA → MPS → CPU입니다. 테스트는 자동으로 선택한 장치에서 실제 게임 화면으로 역전파와 가중치 변경을 확인합니다. MPS를 사용할 수 없다는 오류가 발생하면 아래 명령으로 설치 상태를 확인하세요.

```bash
python -c "import torch,platform; print(platform.machine(), torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.backends.mps.is_available())"
```

## 2. 학습 시작과 중단

새 실행은 `runs/RUN_ID`에 저장됩니다. 기본 목표는 1억 스텝입니다. 10억 스텝을 목표로 할 경우 `--steps 1000000000`을 추가하세요.

```bash
python -m train --device mps
```

중단하려면 **Ctrl+C를 한 번 누르고** `saved step=... resume=...`가 출력된 뒤 종료될 때까지 기다립니다. 현재 스텝을 마치고 저장합니다. 검증 중 중단하면 해당 검증의 일부 결과로 최고 기록을 갱신하지 않습니다.

| 파일 | runs/RUN_ID 안의 내용 |
|---|---|
| resume.sqlite | 이어서 학습할 때 필요한 상태. 한 실행에서 같은 파일을 갱신 |
| latest.pt | 마지막 저장 시점의 평가용 가중치 |
| best.pt | 완료된 검증의 최고 평균 점수 가중치. 첫 유효 검증 후 생성 |
| train.log | 터미널 로그. 재개할 때 이어 쓰기 |
| events.out.tfevents.* | TensorBoard 지표. 재개 시 같은 폴더에 이벤트 파일 추가 |

### 학습 에피소드 로그

게임이 끝날 때마다 화면과 `train.log`에 학습 정책(ε-greedy)으로 얻은 원점수 `behavior_score`와 행동 스텝 수 `length`를 기록합니다. 생명 하나를 잃어도 같은 게임이면 계속 합산합니다. `eval_mean`은 별도 평가 정책의 결과입니다.

- `mean100`은 최근 100게임의 평균입니다. 100게임 미만이면 완료된 게임만 사용합니다.
- `delta100`은 최근 100게임 평균에서 그 직전 100게임 평균을 뺀 점수입니다. 저장된 게임이 200개 미만이면 `N/A`입니다.
- `episode`는 이 로그를 사용한 뒤 완료한 게임 수입니다. 이전 버전에서 재개하면 번호는 1부터 시작하며 평균에는 저장된 점수 이력도 포함합니다.

### 이어서 학습

`RUN_ID`를 로그에 표시된 실제 실행 폴더명으로 바꿉니다. 같은 폴더에 두 학습 프로세스를 동시에 실행하지 마세요.

```bash
python -m train --device mps --resume runs/RUN_ID
```

- DQN은 온라인·타깃 네트워크, centered RMSProp, 리플레이 배열과 순환 위치, 샘플 캐시, 검증 배치, 게임 진행 상태, 난수 상태, 누적 스텝, 최고 점수를 복원합니다. 탐색률은 복원한 스텝에서 계산합니다.
- DQN은 125,000스텝마다 자동 저장합니다. 1,024개 슬롯 단위로 변경된 블록을 압축합니다. 한 트랜잭션에서 모델 상태와 함께 갱신합니다. 새 학습의 기본 리플레이 용량은 200만 프레임(약 14.11 GB)입니다. 재개 시 저장된 용량을 유지합니다. 디스크 사용량은 압축률과 임시 저널에 따라 달라집니다. `--save-interval`로 새 실행의 주기를 지정합니다.
- 강제 종료 시 마지막으로 저장이 완료된 상태까지만 복구합니다. 첫 저장 전에는 복원할 수 없습니다. 실행 폴더를 옮길 때는 정상 종료 후 폴더 전체를 복사하세요. 같은 코드 버전과 ALE 버전을 권장합니다. 다른 장치에서 동일한 수치 결과를 보장하지 않습니다.
- DQN 재개 시 기본적으로 저장된 목표를 유지합니다. 기존 5천만 스텝 실행을 누적 1억 스텝까지 연장하려면 재개 명령에 `--steps 100000000`을 추가하세요. 다음 저장부터 변경한 목표가 유지됩니다. `--weights`는 DQN 가중치로 새 학습을 시작할 때만 사용합니다. 이전 8채널 가중치는 현재 4채널 모델과 호환되지 않습니다.

```bash
tensorboard --logdir runs
```

## 3. Nature DQN

[Mnih 외, 2015](https://doi.org/10.1038/nature14236)와 [공개 DQN 3.0 실행 설정](https://github.com/google-deepmind/dqn/blob/master/run_cpu), [학습 코드](https://github.com/google-deepmind/dqn/blob/master/dqn/NeuralQLearner.lua)를 기준으로 구현했습니다.

| 설정 | 기본값 |
|---|---|
| 입력 | 최근 RGB 2장 최대값 처리 후 흑백 84 × 84 관측 4장 |
| 행동 | 4프레임 반복, 시작 및 생명 손실 시 자동 FIRE |
| 학습 | 1억 관측 스텝, 워밍업 5만, 4스텝마다 32개 학습 |
| 리플레이 | 200만 프레임, 균등 추출 |
| 보상 | 학습 시 −1~1로 제한. 생명 손실은 학습상 종료, 별도 감점 없음 |
| 할인율과 타깃 | 0.99, 10,000스텝마다 동기화 |
| 최적화 | centered RMSProp, 학습률 0.00025, 평균 감쇠 0.95, 제곱근 안에 0.01 추가 |
| 탐색 | 워밍업 이후 100만 스텝 동안 ε을 1에서 0.01(1%)로 선형 감소 후 유지 |
| 학습 중 검증 | 25만 스텝마다 12만 5천 행동 스텝, 완료 게임 원점수 평균 |
| 화면 없는 최종 평가 | 30게임, 무작위 NOOP 시작, 게임당 최대 18,000프레임 |

DQN_Large의 검증·평가·렌더링에서는 최대 Q값 행동을 선택합니다. 90스텝 연속 무득점(약 6초)이면 패들 제어만 매 프레임 수행합니다. 탈출 중 득점한 프레임에서만 행동 반복을 일찍 끝냅니다. 관측 이력을 유지하고 득점 직후 화면으로 Greedy 행동을 다시 선택해 다음 프레임부터 4프레임 주기를 새로 시작합니다. 공이 내려올 때 별도 ALE에서 최대 8프레임 동안 이동 시작 시점과 지속 시간을 바꿔 보고, 반사가 확인된 후보에서 방향 → 반사각 → 충돌 위치 순으로 각 단계마다 균등하게 추첨합니다. 충돌 프레임부터 4프레임 동안의 최초 수평 이동 방향과 가로·세로 이동 거리 비율로 방향과 각도를 추정합니다. 직전 경로도 다시 선택할 수 있습니다. 후보가 없으면 Greedy 행동을 유지합니다. 무득점이 60초를 넘어도 이 방식을 유지합니다. 벽돌을 깨거나 생명을 잃으면 즉시 Greedy로 복귀하고 타이머를 초기화합니다. 기존 실행을 재개할 때 검증이 활성화되어 있고 best.pt가 있으면 새 정책으로 재평가합니다. 재평가에 성공하면 가중치와 기존 최고점 스텝을 유지하고 비교 점수만 새 평균으로 교체합니다. 완료된 게임이 없으면 이전 기록을 보존하고 학습을 계속합니다. 다음 검증에서 시드를 1 증가시켜 두 모델을 같은 조건으로 평가하며, 재평가가 성공할 때까지 best.pt를 교체하지 않습니다.

렌더링과 직접 플레이는 시간 제한 없이 게임 종료 또는 사용자가 종료할 때까지 진행됩니다.

학습 스텝은 공개 코드의 관측 처리 단위로 생명 경계도 포함합니다. 평가 중에는 학습 환경을 보존합니다. 학습, 평가, 렌더링 및 직접 플레이에서 게임 시작과 생명 손실 후 자동으로 발사합니다. DQN은 생명을 잃으면 학습·검증·렌더링 모두 이전 화면 기록을 비우고 NOOP 2~31회 후 FIRE를 실행합니다. 새 입력은 빈 프레임 3장과 새 관측 1장으로 구성됩니다. 학습·검증·렌더링·직접 플레이 모두 게임 원점수가 864점에 도달하면 남은 생명과 관계없이 즉시 종료합니다. 생명 손실 감점과 클리어 보너스는 없습니다. PyTorch와 최신 ALE, OpenCV를 사용하므로 원본 Torch7 실행과 동일한 점수를 보장하지 않습니다.

학습 중에는 무득점 시간과 관계없이 ε-greedy를 유지하고 정상적으로 리플레이에 저장합니다. 6초 무득점 패들 제어는 검증·평가·렌더링에만 적용합니다.

## 4. 평가와 직접 플레이

```bash
python -m evaluate --weights runs/RUN_ID/best.pt --device mps --episodes 30 --seed 1000
python -m evaluate --weights runs/RUN_ID/latest.pt --render --episodes 1
python -m evaluate --human --episodes 1
```

화면에서 Esc로 종료합니다. 직접 플레이는 좌우 방향키와 스페이스바를 사용합니다. 평가 원점수는 생명 손실 감점 없이 집계합니다.

## 5. 작은 CPU 실행으로 확인하기

```bash
python -m train --device cpu --capacity 100 --warmup 32 --steps 100 --eval-interval 0
python -m train --device cpu --resume runs/RUN_ID --steps 200
```

짧은 테스트에서는 검증을 생략하므로 best.pt가 생성되지 않습니다.
