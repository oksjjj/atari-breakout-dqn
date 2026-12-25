"""PPO-Clip. DQN과 화면 전처리 및 CNN 구조를 공유한다."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from atari import network, pixels


class Agent(nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.encoder = network(actions)[:-1]
        self.policy = nn.Linear(512, actions)
        self.value = nn.Linear(512, 1)

    def forward(self, states):
        features = self.encoder(states)
        return Categorical(logits=self.policy(features), validate_args=False), self.value(features).squeeze(-1)


def gae(rewards, values, terminals, bootstrap, gamma=0.99, lam=0.95):
    advantage = np.zeros_like(rewards)
    carry = 0.0
    for t in reversed(range(len(rewards))):
        discount = gamma * (1 - terminals[t])
        delta = rewards[t] + discount * bootstrap - values[t]
        carry = delta + discount * lam * carry
        advantage[t] = carry
        bootstrap = values[t]
    return advantage, advantage + values


def optimize(model, optimizer, rollout, bootstrap, device, clip):
    states, actions, logp, values, rewards, terminals = map(np.stack, zip(*rollout))
    adv, returns = gae(rewards, values, terminals, bootstrap)
    states = states.reshape(-1, *states.shape[2:])
    actions, logp, adv, returns = [torch.as_tensor(a.flatten(), device=device)
                                    for a in (actions, logp, adv, returns)]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    # 롤아웃마다 3 epoch, 8개 환경 × 128스텝이면 미니배치 32개.
    for _ in range(3):
        for idx in torch.randperm(len(states)).split(32):
            i = idx.to(device)
            dist, value = model(pixels(states[idx.numpy()], device))
            ratio = (dist.log_prob(actions[i]) - logp[i]).exp()
            clipped = ratio.clamp(1 - clip, 1 + clip)
            policy_loss = -torch.minimum(ratio * adv[i], clipped * adv[i]).mean()
            value_loss = (value - returns[i]).square().mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
    return loss.item()


def policy_actor(model, device, seed):
    """독립 난수로 학습된 정책에서 표본을 뽑는다. 학습용 난수에는 영향이 없다."""
    generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def choose(state):
        dist, _ = model(pixels(state[None], device))
        return int(torch.multinomial(dist.probs.cpu(), 1, generator=generator).item())
    return choose
