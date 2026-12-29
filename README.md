# Atari Breakout · DQN과 PPO

DQN 코드는 `DQN/`, CNN 확장 모델은 `DQN_Large/`, PPO 코드는 `PPO/`에 있습니다. 공통 환경과 전처리는 `atari.py`, 평가와 화면 출력은 `playback.py`, 저장과 재개는 `runtime.py`에서 관리합니다.

저장소 루트에서 모든 명령을 실행합니다. 학습 결과는 알고리즘별로 분리됩니다. 두 모델은 같은 Atari 전처리를 사용하며 가중치 형식은 서로 다릅니다.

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

아래 명령 중 하나를 선택합니다. 실행마다 새 폴더를 만들고 첫 로그에 경로를 출력합니다.

```bash
python -m DQN.train --device mps
python -m DQN_Large.train --device mps
python -m PPO.train --device mps
```

**DQN_Large**는 DQN의 CNN 채널만 32·64·64에서 64·128·128로 확장합니다. FC 출력은 512로 유지하며, 마지막 CNN의 출력에 맞춰 FC 입력은 6,272로 늘어납니다. DQN의 학습·평가·저장 코드를 공유하며 기본 목표도 1억 스텝입니다. 10억 스텝을 목표로 할 경우 시작 명령에 `--steps 1000000000`을 추가하세요.

모델 구조가 다르므로 처음에는 새 학습을 시작하세요. 기존 DQN과 DQN_Large의 가중치와 재개 폴더는 서로 호환되지 않습니다. 각 모델의 결과는 별도 폴더에 저장됩니다.

중단하려면 **Ctrl+C를 한 번 누르고** `saved step=... resume=...`가 출력된 뒤 종료될 때까지 기다립니다. DQN은 현재 스텝, PPO는 현재 롤아웃과 최적화를 마치고 저장합니다. 검증 중 중단하면 해당 검증의 일부 결과로 최고 기록을 갱신하지 않습니다.

| 파일 | DQN/runs/RUN_ID, DQN_Large/runs/RUN_ID 또는 PPO/runs/RUN_ID 안의 내용 |
|---|---|
| resume.sqlite | 이어서 학습할 때 필요한 상태. 한 실행에서 같은 파일을 갱신 |
| latest.pt | 마지막 저장 시점의 평가용 가중치 |
| best.pt | 완료된 검증의 최고 평균 점수 가중치. 첫 유효 검증 후 생성 |
| train.log | 터미널 로그. 재개할 때 이어 쓰기 |
| events.out.tfevents.* | TensorBoard 지표. 재개 시 같은 폴더에 이벤트 파일 추가 |

### 이어서 학습

`RUN_ID`를 로그에 표시된 실제 실행 폴더명으로 바꿉니다. 같은 폴더에 두 학습 프로세스를 동시에 실행하지 마세요.

```bash
python -m DQN.train --device mps --resume DQN/runs/RUN_ID
python -m DQN_Large.train --device mps --resume DQN_Large/runs/RUN_ID
python -m PPO.train --device mps --resume PPO/runs/RUN_ID
```

- DQN은 온라인·타깃 네트워크, centered RMSProp, 리플레이 배열과 순환 위치, 샘플 캐시, 검증 배치, 게임 진행 상태, 난수 상태, 누적 스텝, 최고 점수를 복원합니다. 탐색률은 복원한 스텝에서 계산합니다.
- DQN은 125,000스텝마다 자동 저장합니다. 1,024개 슬롯 단위로 변경된 블록을 압축합니다. 한 트랜잭션에서 모델 상태와 함께 갱신합니다. 새 학습의 기본 리플레이 용량은 DQN 100만 프레임(약 7.06 GB), DQN_Large 200만 프레임(약 14.11 GB)입니다. 재개 시 저장된 용량을 유지합니다. 디스크 사용량은 압축률과 임시 저널에 따라 달라집니다. `--save-interval`로 새 실행의 주기를 지정합니다.
- PPO는 최신 정책으로 모은 데이터를 사용하고 업데이트 후 비웁니다. 리플레이 버퍼가 필요 없습니다. 정책·가치 신경망, Adam, 각 환경의 상태, 난수, 스텝과 기록을 롤아웃 경계에서 저장합니다. 자동 저장은 125,000스텝 경계를 넘긴 직후와 평가 후에 이뤄집니다.
- 강제 종료 시 마지막으로 저장이 완료된 상태까지만 복구합니다. 첫 저장 전에는 복원할 수 없습니다. 실행 폴더를 옮길 때는 정상 종료 후 폴더 전체를 복사하세요. 같은 코드 버전과 ALE 버전을 권장합니다. 다른 장치에서 동일한 수치 결과를 보장하지 않습니다.
- DQN 재개 시 기본적으로 저장된 목표를 유지합니다. 기존 5천만 스텝 실행을 누적 1억 스텝까지 연장하려면 재개 명령에 `--steps 100000000`을 추가하세요. 다음 저장부터 변경한 목표가 유지됩니다. PPO 재개 시 기존 목표와 학습 일정을 유지합니다. `--weights`는 DQN 가중치로 새 학습을 시작할 때만 사용합니다. 이전 8채널 가중치는 현재 4채널 모델과 호환되지 않습니다.

```bash
tensorboard --logdir_spec DQN:DQN/runs,DQN_Large:DQN_Large/runs,PPO:PPO/runs
```

## 3. Nature DQN

[Mnih 외, 2015](https://doi.org/10.1038/nature14236)와 [공개 DQN 3.0 실행 설정](https://github.com/google-deepmind/dqn/blob/master/run_cpu), [학습 코드](https://github.com/google-deepmind/dqn/blob/master/dqn/NeuralQLearner.lua)를 기준으로 구현했습니다.

| 설정 | 기본값 |
|---|---|
| 입력 | 최근 RGB 2장 최대값 처리 후 흑백 84 × 84 관측 4장 |
| 행동 | 4프레임 반복, 시작 및 생명 손실 시 자동 FIRE |
| 학습 | 1억 관측 스텝, 워밍업 5만, 4스텝마다 32개 학습 |
| 리플레이 | 100만 프레임, 균등 추출 |
| 보상 | 학습 시 −1~1로 제한. 생명 손실은 학습상 종료, 별도 감점 없음 |
| 할인율과 타깃 | 0.99, 10,000스텝마다 동기화 |
| 최적화 | centered RMSProp, 학습률 0.00025, 평균 감쇠 0.95, 제곱근 안에 0.01 추가 |
| 탐색 | 워밍업 이후 100만 스텝 동안 ε을 1에서 0.1로 선형 감소 후 유지 |
| 학습 중 검증 | 25만 스텝마다 12만 5천 행동 스텝, 조건부 ε-greedy, 완료 게임 원점수 평균 |
| 화면 없는 최종 평가 | 30게임, 조건부 ε-greedy, 무작위 NOOP 시작, 게임당 최대 18,000프레임 |

DQN과 DQN_Large의 검증·평가·렌더링에서는 최대 Q값 행동을 선택합니다. 90스텝 연속 무득점(약 6초)이면 패들 제어만 매 프레임 수행합니다. 모델 입력과 평가 스텝은 기존 4프레임 간격을 유지합니다. 공이 내려올 때 별도 ALE에서 최대 8프레임 동안 이동 시작 시점과 지속 시간을 바꿔 보고, 반사가 확인된 서로 다른 충돌 위치 중 하나를 균등하게 뽑습니다. 후보가 없으면 Greedy 행동을 유지합니다. 무득점이 60초를 넘어도 이 방식을 유지합니다. 벽돌을 깨거나 생명을 잃으면 즉시 Greedy로 복귀하고 타이머를 초기화합니다. 기존 실행을 재개할 때 검증이 활성화되어 있고 best.pt가 있으면 새 정책으로 재평가합니다. 재평가에 성공하면 가중치와 기존 최고점 스텝을 유지하고 비교 점수만 새 평균으로 교체합니다. 완료된 게임이 없으면 이전 기록을 보존하고 학습을 계속합니다. 다음 검증에서 시드를 1 증가시켜 두 모델을 같은 조건으로 평가하며, 재평가가 성공할 때까지 best.pt를 교체하지 않습니다. PPO와 DQN 학습 행동 선택은 그대로입니다.

DQN·PPO 렌더링과 직접 플레이는 시간 제한 없이 게임 종료 또는 사용자가 종료할 때까지 진행됩니다.

학습 스텝은 공개 코드의 관측 처리 단위로 생명 경계도 포함합니다. 평가 중에는 학습 환경을 보존합니다. DQN과 PPO 모두 학습, 평가, 렌더링 및 직접 플레이에서 게임 시작과 생명 손실 후 자동으로 발사합니다. DQN은 생명을 잃으면 학습·검증·렌더링 모두 이전 화면 기록을 비우고 NOOP 2~31회 후 FIRE를 실행합니다. 새 입력은 빈 프레임 3장과 새 관측 1장으로 구성됩니다. 학습·검증·렌더링·직접 플레이 모두 게임 원점수가 864점에 도달하면 남은 생명과 관계없이 즉시 종료합니다. 생명 손실 감점과 클리어 보너스는 없습니다. PyTorch와 최신 ALE, OpenCV를 사용하므로 원본 Torch7 실행과 동일한 점수를 보장하지 않습니다.

## 4. PPO

[Schulman 외, 2017](https://arxiv.org/abs/1707.06347)의 Atari 설정을 참고한 PPO-Clip입니다. 기본 5천만 행동 스텝, 환경 8개에서 각 128스텝을 모읍니다. 한 프로세스에서 환경을 순차 진행하고 신경망에 묶어서 입력합니다.

- GAE λ=0.95, 할인율 0.99, 미니배치 32, 3 epoch, 가치 손실 계수 0.5, 엔트로피 계수 0.01
- Adam 학습률 0.00025와 clip 범위 0.1을 선형 감소시킵니다.
- 검증은 25만 스텝 경계를 넘은 롤아웃 종료 시 정책 분포에서 행동을 추출해 게임별 시간 제한 없이 30게임의 원점수 평균을 사용합니다. DQN 학습 중 검증과 예산이 다르므로 비교에는 최종 평가를 사용하세요.

## 5. 평가와 직접 플레이

```bash
python -m DQN.evaluate --weights DQN/runs/RUN_ID/best.pt --device mps --episodes 30 --seed 1000
python -m DQN_Large.evaluate --weights DQN_Large/runs/RUN_ID/best.pt --device mps --episodes 30 --seed 1000
python -m PPO.evaluate --weights PPO/runs/RUN_ID/best.pt --device mps --episodes 30 --seed 1000
python -m DQN.evaluate --weights DQN/runs/RUN_ID/latest.pt --render --episodes 1
python -m DQN_Large.evaluate --weights DQN_Large/runs/RUN_ID/latest.pt --render --episodes 1
python -m PPO.evaluate --weights PPO/runs/RUN_ID/latest.pt --render --episodes 1
python -m DQN.evaluate --human --episodes 1
```

화면에서 Esc로 종료합니다. 직접 플레이는 좌우 방향키와 스페이스바를 사용합니다. 평가 원점수는 생명 손실 감점 없이 집계합니다.

## 6. 작은 CPU 실행으로 확인하기

```bash
python -m DQN.train --device cpu --capacity 100 --warmup 32 --steps 100 --eval-interval 0
python -m DQN.train --device cpu --resume DQN/runs/RUN_ID --steps 200
python -m PPO.train --device cpu --steps 64 --envs 2 --horizon 16 --eval-interval 0
```

짧은 테스트에서는 검증을 생략하므로 best.pt가 생성되지 않습니다.
