import numpy as np
import torch
import source

from ... import rl
from ...simulators import go_env


def encode_observations(boards):
    """Pack board labels, signed komi and capture difference into three planes.

    Komi is divided by ``NUM_POINTS + KOMI`` and captures by ``NUM_POINTS``.
    Plain boards, such as the imitation data, have zero-valued extra planes.
    """
    board_values = torch.as_tensor(np.stack([np.asarray(board) for board in boards])).float()
    features = torch.tensor(
        [[getattr(board, "komi", 0.0) / (go_env.NUM_POINTS + go_env.KOMI),
          getattr(board, "capture_difference", 0) / go_env.NUM_POINTS]
         for board in boards],
        dtype=torch.float32,
    )
    planes = features[:, :, None, None].expand(-1, -1, go_env.BOARD_SIZE, go_env.BOARD_SIZE)
    return torch.cat([board_values[:, None], planes], dim=1)

def choose_action(policy, board, T=0):
    """Choose a legal action using the board and its attached scalar features.

    The plan:
    - infers the policy
    - masks illegal moves
    - samples from resulting logits (should use rl.utils.sample_action)

    Parameters
    ----------
    policy : torch.nn.Module
        Maps a board to the logits of all actions.
    board : numpy.ndarray
        Board of shape ``(9, 9)`` from the point of view of the player to move.
        ``GoBoard`` also supplies signed komi and capture difference; plain
        boards supply zero for both, as in the imitation data.
    T : float
        Temperature of the choice, see ``rl.utils.sample_action``. ``T = 0``
        always takes the most likely action.

    Returns
    -------
    int
        Index of the chosen action.
    """
    ## YOUR CODE HERE
    tensor = encode_observations([board])
    with torch.no_grad():
        logits = policy(tensor)[0]
        b = torch.as_tensor(go_env.legal_mask(board))
        logits = torch.where(b, logits, -torch.inf)
    return rl.utils.sample_action(logits, T=T)


def _symmetry_permutations(size=go_env.BOARD_SIZE):
    """The 8 symmetries of the board (4 rotations, each with and without a reflection).

    Row ``s`` of ``points`` maps the points of a transformed board to the
    points of the original one: ``new.flatten()[p] = old.flatten()[points[s, p]]``.
    Row ``s`` of ``actions`` maps the actions the other way: an action ``a`` of
    the original board is ``actions[s, a]`` on the transformed one. The pass
    (the last action) stays the pass.
    """
    grid = torch.arange(size * size).reshape(size, size)
    points = []
    for k in range(4):
        rotated = torch.rot90(grid, k)
        points += [rotated.flatten(), rotated.T.flatten()]
    points = torch.stack(points)
    actions = torch.cat(
        [points.argsort(dim=1), torch.full((len(points), 1), size * size)], dim=1)
    return points, actions


def make_random_symmetry(seed=0):
    """Build a ``batch_transform`` for ``rl.trainer.train_imitation_learning``.

    Every board of a batch gets one of the 8 symmetries of the board, chosen at
    random, and the expert's action is moved with it. A rotated or reflected
    position with the same move is as good a demonstration as the original, so
    the network sees 8 times more different positions and remembers single
    games less.

    Parameters
    ----------
    seed : int
        Seed of the choice of the symmetries.

    Returns
    -------
    callable
        Function of ``(boards, actions)``: boards ``(N, 9, 9)`` and actions
        ``(N,)`` on any device, returns both transformed.
    """
    generator = torch.Generator().manual_seed(seed)
    point_maps, action_maps = _symmetry_permutations()

    def transform(boards, actions):
        symmetry = torch.randint(len(point_maps), (len(boards),), generator=generator)
        points = point_maps[symmetry].to(boards.device)
        flat = boards.flatten(start_dim=1).gather(1, points)
        new_actions = action_maps[symmetry].to(actions.device).gather(1, actions[:, None])[:, 0]
        return flat.reshape(boards.shape), new_actions

    return transform
