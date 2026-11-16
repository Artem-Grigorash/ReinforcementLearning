"""Environments for learning from rewards, and the episodes played in them.

Every task has the same small interface, so that one training loop fits all
of them:

- ``reset(seed)`` starts an episode and returns the first observation;
- ``step(action)`` returns ``(observation, reward, done)``;
- ``encode(observations)`` turns a list of observations into the input of
  the networks;
- ``legal_mask(observation)`` tells which actions may be chosen, or is
  ``None`` if all of them may.
"""

import numpy as np
import torch

from ..networks.crafter import utils as crafter_utils
from ..progress import ProgressBar
from ..simulators import crafter_env, go_env
from ..torch_threads import single_thread
from . import utils


class GoTask:
    """Go on a 9x9 board against the bot of ``go_env``.

    The bot plays at random, but captures stones when it can and never fills
    its own eyes. The agent is black on even seeds and white on odd seeds.

    Reward: ``CAPTURE_REWARD`` for every stone the agent captures, and at the
    end of the game ``+1`` for a win and ``-1`` for a loss (area scoring with
    komi, as in ``go_env.win_rate``).
    """

    num_actions = go_env.NUM_ACTIONS
    CAPTURE_REWARD = 0.02

    def __init__(self):
        self._env = go_env.GoEnv()
        self._captured = 0

    def reset(self, seed):
        board = self._env.reset(seed)
        self._captured = self._env.captured_by_agent
        return board

    def step(self, action):
        board, done = self._env.step(action)
        captured = self._env.captured_by_agent
        reward = self.CAPTURE_REWARD * (captured - self._captured)
        self._captured = captured
        if done:
            reward += 1.0 if self._env.agent_won() else -1.0
        return board, reward, done

    def encode(self, observations):
        """Boards as the integer tensor of shape ``(N, 9, 9)`` the Go networks read."""
        return torch.as_tensor(np.stack(observations)).long()

    def legal_mask(self, observation):
        return go_env.legal_mask(observation)


class CrafterTask:
    """Crafter, the world of ``crafter_env`` (at most 150 steps).

    Reward: 1 for every goal of ``crafter_env.GOALS`` (collect wood, place a
    table, make a wood pickaxe, collect stone) that the agent reaches for the
    first time in the episode, 0 otherwise. Random play reaches about 0.9
    goals per episode, nearly always only the wood.

    The health of the agent, the reward of ``crafter_env.evaluate_policy``,
    is not rewarded here: random play already survives most episodes of 150
    steps, so the health hardly tells good actions from bad ones, and it hides
    the reward of the goals.
    """

    num_actions = crafter_env.NUM_ACTIONS

    def __init__(self, length=crafter_env.EPISODE_LENGTH):
        self._env = crafter_env.CrafterEnv(length=length)
        self._goals = 0

    def reset(self, seed):
        observation = self._env.reset(seed)
        self._goals = self._env.reached_goals()
        return observation

    def step(self, action):
        maps, features, done = self._env.step(action)
        goals = self._env.reached_goals()
        reward = float(goals - self._goals)
        self._goals = goals
        return (maps, features), reward, done

    def reached_goals(self):
        """Goals of ``crafter_env.GOALS`` reached in the current episode."""
        return self._env.reached_goals()

    def encode(self, observations):
        """Observations as the ``(N, 47, 9, 9)`` images the Crafter networks read."""
        maps = np.stack([observation[0] for observation in observations])
        features = np.stack([observation[1] for observation in observations])
        return crafter_utils.encode_observation(maps, features)

    def legal_mask(self, observation):
        return None


def sample_episode(task, policy, seed, generator):
    """Play one episode, sampling every action from the policy.

    The policy is put in evaluation mode. Illegal actions are never sampled.

    Parameters
    ----------
    task : GoTask or CrafterTask
        The environment.
    policy : torch.nn.Module
        Maps encoded observations to the logits of all actions.
    seed : int
        Seed of the episode (the world, the colors, the bot).
    generator : torch.Generator
        Source of the random choices of the actions.

    Returns
    -------
    dict
        One entry per step: ``"observations"`` (list), ``"actions"`` (int64
        array), ``"rewards"`` (float64 array) and ``"legal_masks"`` (boolean
        array of shape ``(T, num_actions)``, or ``None`` if every action is
        always legal).
    """
    policy.eval()
    observation = task.reset(seed)
    observations, actions, rewards, masks = [], [], [], []
    done = False
    with torch.no_grad(), single_thread():
        while not done:
            logits = policy(task.encode([observation]))[0]
            mask = task.legal_mask(observation)
            if mask is not None:
                logits = utils.mask_logits(logits[None], mask[None])[0]
                masks.append(mask)
            probabilities = torch.softmax(logits, dim=-1)
            action = int(torch.multinomial(probabilities, 1, generator=generator))
            next_observation, reward, done = task.step(action)
            observations.append(observation)
            actions.append(action)
            rewards.append(reward)
            observation = next_observation
    return {
        "observations": observations,
        "actions": np.array(actions, dtype=np.int64),
        "rewards": np.array(rewards, dtype=np.float64),
        "legal_masks": np.stack(masks) if masks else None,
    }


def sample_episodes(task, policy, iteration, episodes_per_iteration, generator,
                    episode_callbacks=()):
    """Play the episodes of one training iteration with ``sample_episode``.

    Episode ``k`` of iteration ``iteration`` (counted from 0) is played in
    the world of the seed ``iteration * episodes_per_iteration + k``, so that
    every iteration sees new worlds and two runs see the same ones.

    Parameters
    ----------
    task, policy, generator
        As in ``sample_episode``.
    iteration : int
        Number of the iteration, from 0.
    episodes_per_iteration : int
        Episodes to play.
    episode_callbacks : sequence of callable
        Called in order as ``callback(num_episodes, episode_return)`` after
        every episode: the episodes played in the training so far (counted
        over all iterations) and the total reward of the episode.

    Returns
    -------
    list of dict
        The episodes, see ``sample_episode``.
    """
    episodes = []
    for episode in range(episodes_per_iteration):
        number = iteration * episodes_per_iteration + episode
        episodes.append(sample_episode(task, policy, seed=number, generator=generator))
        for callback in episode_callbacks:
            callback(number + 1, float(episodes[-1]["rewards"].sum()))
    return episodes


def stack_episodes(task, episodes):
    """All steps of several episodes as one batch, in the order of the episodes.

    Returns
    -------
    tuple
        ``(inputs, actions, legal_masks)``: the encoded observations
        (``task.encode``), the actions (int64 array) and the legal masks
        (boolean array of shape ``(N, num_actions)``, or ``None`` if every
        action is legal).
    """
    inputs = task.encode([observation for episode in episodes
                          for observation in episode["observations"]])
    actions = np.concatenate([episode["actions"] for episode in episodes])
    legal_masks = None
    if episodes[0]["legal_masks"] is not None:
        legal_masks = np.concatenate([episode["legal_masks"] for episode in episodes])
    return inputs, actions, legal_masks


def mean_return(episodes):
    """Mean total reward of the episodes."""
    return float(np.mean([episode["rewards"].sum() for episode in episodes]))


def evaluate(task, policy, seeds, seed=0, show_progress=True):
    """Test a policy: one episode per seed, the actions sampled from the policy.

    A policy trained from rewards is a distribution: it is tested as it
    played during the training, with sampled actions (``sample_episode``).

    Parameters
    ----------
    task : GoTask or CrafterTask
        The environment.
    policy : torch.nn.Module
        Maps encoded observations to the logits of all actions.
    seeds : sequence of int
        One episode per seed.
    seed : int
        Seed of the random choices of the actions.
    show_progress : bool
        Show a progress bar of the episodes, the time left and the mean
        return so far.

    Returns
    -------
    dict
        ``"mean_return"`` and ``"mean_steps"`` over the episodes, and, for a
        task with goals (``CrafterTask``), ``"mean_goals"``: the goals reached
        per episode.
    """
    generator = torch.Generator().manual_seed(seed)
    seeds = list(seeds)
    bar = ProgressBar(len(seeds), "test episodes", enabled=show_progress)
    returns, steps, goals = [], [], []
    for episode_seed in seeds:
        episode = sample_episode(task, policy, int(episode_seed), generator)
        returns.append(episode["rewards"].sum())
        steps.append(len(episode["actions"]))
        if hasattr(task, "reached_goals"):
            goals.append(task.reached_goals())
        bar.update(mean_return=f"{np.mean(returns):.3f}")
    result = {"mean_return": float(np.mean(returns)), "mean_steps": float(np.mean(steps))}
    if goals:
        result["mean_goals"] = float(np.mean(goals))
    return result
