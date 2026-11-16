"""Environments of the policy gradient homeworks.

Every task has the same small interface, so that one training loop fits all of
them: ``reset(seed)``, ``step(action)`` (which returns a reward), ``encode``
(observations to a network input) and ``legal_mask`` (which actions may be
sampled, or ``None`` if all of them).
"""

import numpy as np
import torch
from torch import nn

from . import (
    cartpole_imitation,
    crafter_imitation,
    go_imitation,
    imitation,
)
from .progress import ProgressBar
from .simulators import cartpole_env, crafter_env, go_env, minigrid_env


class CartPoleTask:
    """Reward 1 for every step the pole stays up."""

    name = "CartPole"
    num_actions = cartpole_env.NUM_ACTIONS

    def __init__(self):
        self._env = cartpole_env.CartPoleEnv()

    def reset(self, seed):
        return self._env.reset(seed)

    def step(self, action):
        observation, reward, done = self._env.step(action)
        return observation, reward, done

    def encode(self, observations):
        return cartpole_imitation.encode_observation(np.stack(observations))

    def legal_mask(self, observation):
        return None


class FourRoomsTask:
    """Reward 1 at the goal, and a small reward every time the agent gets closer
    to the goal than ever before in the episode.
    """

    name = "FourRooms"
    num_actions = minigrid_env.NUM_ACTIONS
    DISTANCE_REWARD = 0.05

    def __init__(self):
        self._env = minigrid_env.make_env()
        self._best_distance = 0

    def _distance_to_goal(self):
        x, y = self._env.unwrapped.agent_pos
        goal_x, goal_y = minigrid_env.GOAL_POSITION
        return abs(x - goal_x) + abs(y - goal_y)

    def reset(self, seed):
        observation, _ = self._env.reset(seed=int(seed))
        self._best_distance = self._distance_to_goal()
        return observation

    def step(self, action):
        observation, _, terminated, truncated, _ = self._env.step(int(action))
        distance = self._distance_to_goal()
        reward = self.DISTANCE_REWARD * max(0, self._best_distance - distance)
        self._best_distance = min(self._best_distance, distance)
        if terminated:
            reward += 1.0
        return observation, reward, terminated or truncated

    def encode(self, observations):
        return imitation.encode_observation(np.stack(observations))

    def legal_mask(self, observation):
        return None


class CrafterTask:
    """The reward of a step is the health of the agent after it (0 ... 9), so
    the return of an episode grows with the survival time and the health.
    """

    name = "Crafter"
    num_actions = crafter_env.NUM_ACTIONS

    def __init__(self):
        self._env = crafter_env.CrafterEnv()

    def reset(self, seed):
        return self._env.reset(seed)

    def step(self, action):
        maps, features, done = self._env.step(action)
        reward = self._env.step_rewards()[-1]
        return (maps, features), reward, done

    def encode(self, observations):
        maps = np.stack([observation[0] for observation in observations])
        features = np.stack([observation[1] for observation in observations])
        return crafter_imitation.encode_observation(maps, features)

    def legal_mask(self, observation):
        return None


class GoTask:
    """A small reward for every captured stone, and at the end of the game the
    area margin divided by the number of points.
    """

    name = "Go"
    num_actions = go_env.NUM_ACTIONS
    CAPTURE_REWARD = 0.1

    def __init__(self):
        self._env = go_env.GoEnv()
        self._captured = 0

    def reset(self, seed):
        board = self._env.reset(seed)
        self._captured = self._env.captured_by_agent
        return board

    def step(self, action):
        board, done = self._env.step(action)
        reward = self.CAPTURE_REWARD * (self._env.captured_by_agent - self._captured)
        self._captured = self._env.captured_by_agent
        if done:
            reward += self._env.agent_margin() / go_env.NUM_POINTS
        return board, reward, done

    def encode(self, observations):
        return go_imitation.encode_observation(np.stack(observations))

    def legal_mask(self, observation):
        return go_env.legal_mask(observation)


TASKS = {
    "CartPole": CartPoleTask,
    "FourRooms": FourRoomsTask,
    "Crafter": CrafterTask,
    "Go": GoTask,
}


def sample_episode(task, policy, seed, generator):
    """Play one episode, sampling every action from the policy.

    Returns
    -------
    tuple
        ``(observations, actions, rewards)``: lists with one entry per step.
    """
    observation = task.reset(seed)
    observations, actions, rewards = [], [], []
    done = False
    while not done:
        with torch.no_grad():
            logits = policy(task.encode([observation]))[0]
        mask = task.legal_mask(observation)
        if mask is not None:
            logits[torch.as_tensor(~mask)] = -np.inf
        probabilities = torch.softmax(logits, dim=-1)
        action = int(torch.multinomial(probabilities, 1, generator=generator))
        next_observation, reward, done = task.step(action)
        observations.append(observation)
        actions.append(action)
        rewards.append(reward)
        observation = next_observation
    return observations, actions, rewards


def mean_return(task, policy, seeds, generator, show_progress=True):
    """Average total reward of the policy over one episode per seed.

    With ``show_progress`` a progress bar shows the episodes played, the time
    left and the mean return so far.
    """
    seeds = list(seeds)
    bar = ProgressBar(len(seeds), "test episodes", enabled=show_progress)
    totals = []
    for seed in seeds:
        totals.append(sum(sample_episode(task, policy, seed, generator)[2]))
        bar.update(mean_return=f"{np.mean(totals):.3f}")
    return float(np.mean(totals))


class EpisodeProgress:
    """A task that shows a progress bar of the episodes played on it.

    It behaves like the wrapped task (``reset``, ``step``, ``encode``,
    ``legal_mask`` and the attributes) and only watches: after every finished
    episode it redraws the bar with the time left and the mean return of the
    last ``window`` episodes. So a training function that plays episodes on a
    task shows its progress without any change, and gives the same results.

    Parameters
    ----------
    task : object
        One of the ``TASKS``.
    total_episodes : int
        Episodes the training will play, e.g. ``iterations *
        episodes_per_iteration``.
    window : int
        Episodes of the mean return shown, e.g. ``episodes_per_iteration``.
    label : str
        Name of the episodes on the bar.

    Examples
    --------
    >>> watched = EpisodeProgress(task, total_episodes=60 * 16, window=16)
    >>> history = train_policy_gradient(policy, value, watched, iterations=60,
    ...                                 episodes_per_iteration=16, ...)
    """

    def __init__(self, task, total_episodes, window=16, label="training episodes"):
        self._task = task
        self._bar = ProgressBar(total_episodes, label)
        self._window = window
        self._returns = []
        self._episode_return = 0.0

    def __getattr__(self, name):
        return getattr(self._task, name)

    def reset(self, seed):
        self._episode_return = 0.0
        return self._task.reset(seed)

    def step(self, action):
        observation, reward, done = self._task.step(action)
        self._episode_return += reward
        if done:
            self._returns.append(self._episode_return)
            recent = self._returns[-self._window:]
            self._bar.update(mean_return=f"{np.mean(recent):.3f}")
        return observation, reward, done


def build_value_network(task):
    """A small network that predicts one value from the encoded observation.

    It flattens the encoded observation and has one hidden layer. Call it
    after setting the seed, it draws the initial weights.
    """
    encoded = task.encode([task.reset(0)])
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(int(np.prod(encoded.shape[1:])), 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )
