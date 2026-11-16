"""CartPole used by the imitation learning and policy gradient homeworks.

A pole stands on a cart that moves along a track. The agent pushes the cart
left or right in every step and has to keep the pole up. An episode ends when
the pole falls, the cart leaves the track, or after ``MAX_STEPS`` steps.

Observations are vectors of four numbers: cart position, cart velocity, pole
angle and pole angular velocity.
"""

import gymnasium as gym
import numpy as np

from ..progress import ProgressBar
from ..rollouts import show_rollouts  # noqa: F401  (re-exported for the notebooks)

MAX_STEPS = 200
NUM_ACTIONS = 2
OBSERVATION_SIZE = 4
# Typical sizes of the four numbers, used to bring them to about [-1, 1].
OBSERVATION_SCALE = np.array([2.4, 3.0, 0.21, 3.0], dtype=np.float32)
ACTION_NAMES = ("push left", "push right")


class CartPoleEnv:
    """CartPole with a fixed episode length and reproducible episodes."""

    def __init__(self, render=False):
        self._env = gym.make(
            "CartPole-v1",
            max_episode_steps=MAX_STEPS,
            render_mode="rgb_array" if render else None,
        )

    def reset(self, seed):
        """Start an episode and return the first observation."""
        observation, _ = self._env.reset(seed=int(seed))
        return observation.astype(np.float32)

    def step(self, action):
        """Do one action and return ``(observation, reward, done)``."""
        observation, reward, terminated, truncated, _ = self._env.step(int(action))
        return observation.astype(np.float32), float(reward), terminated or truncated

    def render(self, downscale=3):
        """RGB picture of the cart and the pole, for videos."""
        return self._env.render()[::downscale, ::downscale]


def run_episode(env, choose_action, seed, record_frames=False):
    """Play one episode and return ``(steps, frames)``.

    ``choose_action`` maps an observation of shape ``(4,)`` to an action.
    ``steps`` is the number of steps the pole stayed up (at most
    ``MAX_STEPS``). ``frames`` holds a picture of every step when
    ``record_frames`` is set and is empty otherwise.
    """
    observation = env.reset(seed)
    frames = [env.render()] if record_frames else []
    steps = 0
    done = False
    while not done:
        observation, _, done = env.step(choose_action(observation))
        steps += 1
        if record_frames:
            frames.append(env.render())
    return steps, frames


def mean_steps(choose_action, seeds, show_progress=True):
    """Average episode length, one episode per seed.

    With ``show_progress`` a progress bar shows the episodes played, the time
    left and the mean length so far.
    """
    env = CartPoleEnv()
    seeds = list(seeds)
    bar = ProgressBar(len(seeds), "test episodes", enabled=show_progress)
    lengths = []
    for seed in seeds:
        lengths.append(run_episode(env, choose_action, seed)[0])
        bar.update(mean_steps=f"{np.mean(lengths):.1f}")
    return float(np.mean(lengths))
