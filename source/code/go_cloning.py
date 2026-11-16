"""Game-specific part of behavior cloning for 9x9 Go."""

from torch import nn

from . import rl
from .simulators import go_env


def encode_boards(boards):
    """Encode boards of shape ``(N, 9, 9)`` as ``(N, 4, 9, 9)`` binary planes.

    The four planes mark empty points, own stones, opponent stones and points
    forbidden by the ko rule.
    """
    return rl.utils.encode_board(boards, go_env.NUM_BOARD_CLASSES)


def build_policy():
    """Create the policy: three 3x3 convolutions and one linear layer.

    A capture looks the same in every corner of the board, so convolutions
    (the same small filter at every point) fit the problem well.

    Returns
    -------
    torch.nn.Module
        Maps ``(N, 4, 9, 9)`` to logits of shape ``(N, 82)``: 81 points, then pass.
    """
    return nn.Sequential(
        nn.Conv2d(go_env.NUM_BOARD_CLASSES, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * go_env.NUM_POINTS, go_env.NUM_ACTIONS),
    )
