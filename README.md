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

## 2. 실행

먼저 무작위 플레이를 관찰합니다. 화면이 없는 서버에서는 --render를 생략하세요.

```bash
python evaluate.py --device mps --episodes 1 --render
```

짧은 동작 점검에서는 64스텝부터 학습을 시작합니다. 점수 향상을 판단하기에는 짧은 실행입니다.

```bash
python train.py --device mps --steps 200 --warmup 64 --capacity 100
```

본 학습은 아래 명령으로 실행하세요. 장치를 지정하면 해당 장치 사용이 불가능할 때 오류로 알려 드립니다.

```bash
python train.py --device mps
```

CUDA 서버에서는 `--device cuda`, CPU에서는 `--device cpu`를 사용하세요. 장치 옵션을 생략하거나 `--device auto`를 사용하면 자동으로 선택합니다.

다른 터미널에서 같은 가상환경을 활성화하고 아래 명령을 실행한 뒤 [TensorBoard](http://localhost:6006)를 엽니다.

```bash
tensorboard --logdir runs
```

게임별 원점수, 최근 최대 100게임 평균, 게임 길이, 손실, 선택 행동의 평균 Q값, 탐색률, 초당 스텝 수를 기록합니다. 게임 지표는 첫 게임이 끝난 뒤 표시됩니다.

## 3. 평가와 장치 간 이동

시작 로그의 run 경로로 아래 runs/RUN_ID를 바꾸세요. 5만 스텝마다 그리고 정상 완료 시 latest.pt를 갱신합니다. CUDA 서버에서 파일 하나만 맥북으로 복사해도 평가할 수 있습니다.

```bash
python evaluate.py --device mps --weights runs/RUN_ID/latest.pt --episodes 10 --render
python train.py --device mps --weights runs/RUN_ID/latest.pt
```

두 번째 명령은 가중치로 새 학습을 시작합니다. 옵티마이저, 리플레이 버퍼, 탐색률과 스텝은 초기화됩니다. 평가 시 발사 이후에는 Q값이 가장 큰 행동을 선택합니다.

## 4. 코드 읽는 순서

1. dqn.py의 environment에서 4프레임마다 한 번 행동을 선택합니다. 최근 흑백 화면 4장을 쌓아 공의 움직임을 표현합니다. 반복 행동 확률은 0으로 설정합니다.
2. network는 4 × 84 × 84 입력을 합성곱 3개와 완전연결층 2개에 통과시켜 행동별 Q값을 출력합니다.
3. train.py에서 시작 시점과 생명을 잃은 직후에는 FIRE를 실행합니다. 나머지 시점에는 ε-greedy를 사용합니다. 처음 5만 스텝은 무작위로 탐색하고 이후 100만 스텝 동안 ε을 1에서 0.1까지 줄입니다.
4. Replay는 현재와 다음 프레임을 uint8로 저장합니다. 기본 10만 전이의 화면 데이터는 약 1.41 GB입니다. 메모리가 부족하면 --capacity 50000으로 줄일 수 있습니다.
5. update는 보상의 부호만 사용하고 할인율 0.99로 TD 목표를 계산합니다. 4스텝마다 32개 전이를 뽑아 Huber 손실로 학습하며 Adam 학습률은 0.0001입니다. 1만 스텝마다 타깃 신경망을 동기화합니다. 기본 학습 길이는 행동 선택 기준 1천만 스텝입니다.
