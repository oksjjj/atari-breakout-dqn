"""python -m DQN_Large.train --device mps"""
from DQN.train import parse_args, train as train_dqn
from .model import large_network


def train(args):
    train_dqn(args, algorithm="DQN_Large", build_network=large_network)


if __name__ == "__main__":
    train(parse_args(description=__doc__))
