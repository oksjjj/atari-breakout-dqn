from atari import network


def large_network(actions):
    """기본 DQN의 32, 64, 64 채널을 두 배로 늘리고 FC 출력은 512로 유지한다."""
    return network(actions, channels=(64, 128, 128))
