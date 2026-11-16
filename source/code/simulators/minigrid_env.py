"""FourRooms gridworld used by the imitation learning homework.

The environment is MiniGrid's ``FourRooms`` with one fixed wall layout and a
fixed goal. Only the agent's start cell and heading change between episodes.
Observations are compact integer maps of shape ``(19, 19)``.
"""

import gymnasium as gym
import minigrid  # noqa: F401  (registers the MiniGrid environments)
import numpy as np
from minigrid.wrappers import FullyObsWrapper

from ..progress import ProgressBar
from ..rollouts import show_rollouts  # noqa: F401  (re-exported for the notebooks)

LAYOUT_SEED = 0
GOAL_POSITION = (17, 17)
GRID_SIZE = 19
NUM_ACTIONS = 3
ACTION_NAMES = ("turn left", "turn right", "move forward")

# Cell values in an observation: MiniGrid's own object ids (0-9, e.g. 1 is an
# empty cell, 2 a wall and 8 the goal), then the agent as 10 + heading, where
# heading 0, 1, 2, 3 means facing right, down, left, up.
AGENT_OBJECT_ID = 10
NUM_OBSERVATION_CLASSES = 14


class FixedLayoutFourRooms(gym.Wrapper):
    """FourRooms with a fixed layout and goal and a random agent start.

    ``reset(seed=...)`` always builds the same rooms, then places the agent in
    a random free cell with a random heading chosen from ``seed``. Observations
    and the ``step`` interface follow Gymnasium, with the observation replaced
    by the compact ``(19, 19)`` map described in the module docstring.
    """

    def __init__(self, render_mode=None):
        env = gym.make(
            "MiniGrid-FourRooms-v0",
            goal_pos=GOAL_POSITION,
            render_mode=render_mode,
            tile_size=24,
        )
        super().__init__(FullyObsWrapper(env))

    def reset(self, *, seed=None, options=None):
        _, info = self.env.reset(seed=LAYOUT_SEED)
        rng = np.random.default_rng(seed)
        base = self.env.unwrapped
        free_cells = [
            (x, y)
            for x in range(1, base.width - 1)
            for y in range(1, base.height - 1)
            if base.grid.get(x, y) is None
        ]
        base.agent_pos = free_cells[rng.integers(len(free_cells))]
        base.agent_dir = int(rng.integers(4))
        return compact_observation(self.env.observation(base.gen_obs())), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return compact_observation(observation), reward, terminated, truncated, info


def compact_observation(full_observation):
    """Convert a MiniGrid fully observable observation to a ``(19, 19)`` map."""
    image = full_observation["image"]
    compact = image[..., 0].astype(np.uint8)
    agent_cells = compact == AGENT_OBJECT_ID
    compact[agent_cells] = AGENT_OBJECT_ID + image[..., 2][agent_cells]
    return compact


def make_env(render_mode=None, fixed_layout=True):
    """Create the homework environment.

    With ``fixed_layout=False`` the standard FourRooms is returned instead:
    doorways and goal change in every episode.
    """
    if fixed_layout:
        return FixedLayoutFourRooms(render_mode=render_mode)
    env = gym.make("MiniGrid-FourRooms-v0", render_mode=render_mode, tile_size=24)
    return _CompactObservation(FullyObsWrapper(env))


class _CompactObservation(gym.ObservationWrapper):
    def observation(self, observation):
        return compact_observation(observation)


def run_episode(env, choose_action, seed, record_frames=False):
    """Play one episode and return ``(reached_goal, frames)``.

    ``choose_action`` maps an observation of shape ``(19, 19)`` to an action.
    ``frames`` holds RGB images of every step when ``record_frames`` is set and
    is empty otherwise.
    """
    observation, _ = env.reset(seed=seed)
    frames = [env.render()] if record_frames else []
    reached_goal = False
    for _ in range(env.unwrapped.max_steps):
        action = choose_action(observation)
        observation, _, terminated, truncated, _ = env.step(int(action))
        if record_frames:
            frames.append(env.render())
        if terminated or truncated:
            reached_goal = terminated
            break
    return reached_goal, frames


def success_rate(choose_action, seeds, fixed_layout=True, show_progress=True):
    """Fraction of episodes, one per seed, in which the agent reaches the goal.

    With ``show_progress`` a progress bar shows the episodes played, the time
    left and the success rate so far.
    """
    env = make_env(fixed_layout=fixed_layout)
    seeds = list(seeds)
    bar = ProgressBar(len(seeds), "test episodes", enabled=show_progress)
    results = []
    for seed in seeds:
        results.append(run_episode(env, choose_action, seed)[0])
        bar.update(success_rate=f"{np.mean(results):.0%}")
    return float(np.mean(results))
