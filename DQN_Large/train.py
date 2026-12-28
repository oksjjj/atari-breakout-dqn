"""python -m DQN_Large.train --device mps"""
from DQN.train import parse_args as parse_dqn_args, train as train_dqn
from .model import large_network


REPLAY_CAPACITY = 2_000_000


def parse_args(description=__doc__):
    return parse_dqn_args(description=description, default_capacity=REPLAY_CAPACITY)


def train(args):
    train_dqn(args, algorithm="DQN_Large", build_network=large_network)


if __name__ == "__main__":
    train(parse_args())
