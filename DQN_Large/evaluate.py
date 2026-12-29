"""python -m DQN_Large.evaluate --weights DQN_Large/runs/RUN_ID/best.pt --render [--mcts]"""
from DQN.evaluate import main
from .model import large_network
from .mcts import search_policy


if __name__ == "__main__":
    main(build_network=large_network, render_planner=search_policy)
