"""Crafter world used by the imitation learning homework.

Crafter is a 2D survival game. Here the world is small (32x32) and the episode
is short (150 steps). The agent has to unlock four achievements, in this order:
collect wood, place a table, make a wood pickaxe and collect stone.

Observations are compact. ``maps`` has four ``(9, 9)`` layers of what is around
the agent (the terrain, the creatures and plants, their health and their
timers), and
``features`` is a short vector with the inventory, the vital signs of the agent,
whether it sleeps and the time of day.
"""

import collections

import crafter
import numpy as np
from crafter import objects as crafter_objects

from ..progress import ProgressBar
from ..rollouts import (  # noqa: F401  (re-exported for the notebooks)
    reward_panel_frames,
    show_rollouts,
    survival_panel_frames,
)
from ..torch_threads import single_thread

AREA = (32, 32)
EPISODE_LENGTH = 150
# The final videos let the agent play until it dies, but stop an agent that
# survives for this long, so that a video always ends.
VIDEO_EPISODE_LENGTH = 400
VIEW_RADIUS = 4
VIEW_SIZE = 2 * VIEW_RADIUS + 1

# Layers of ``maps``, each of shape (9, 9) around the agent.
#
# Terrain: Crafter's material ids, also under creatures and plants:
# 0 outside of the world, 1 water, 2 grass, 3 stone, 4 path, 5 sand, 6 tree,
# 7 lava, 8 coal, 9 iron, 10 diamond, 11 table, 12 furnace.
NUM_TERRAIN_CLASSES = 13
# Objects: what stands in the cell. Arrows and the agent have a heading, where
# heading 0, 1, 2, 3 means facing left, right, up, down.
COW, ZOMBIE, SKELETON, ARROW, PLANT, RIPE_PLANT, AGENT = 1, 2, 3, 4, 8, 9, 10
OBJECT_NAMES = (
    "nothing",
    "cow",
    "zombie",
    "skeleton",
    "arrow left",
    "arrow right",
    "arrow up",
    "arrow down",
    "plant",
    "ripe plant",
    "agent left",
    "agent right",
    "agent up",
    "agent down",
)
NUM_OBJECT_CLASSES = len(OBJECT_NAMES)
# Health of the creature or plant in the cell, a whole number from 0 to 9, or 0 if
# there is none.
# Timer of the creature or plant in the cell, a number from 0 to 1: the cooldown
# of a zombie (1 right after its attack, 0 when it can attack again), the
# reload time of a skeleton (1 right after a shot, 0 when it can shoot again)
# and the growth of a plant (1 when it is ripe). 0 if there is none.
MAP_LAYERS = ("terrain", "objects", "health", "timer")
NUM_MAP_LAYERS = len(MAP_LAYERS)
ZOMBIE_COOLDOWN = 5  # steps between two attacks of a zombie
SKELETON_RELOAD = 4  # steps between two shots of a skeleton
PLANT_RIPE_AGE = 300  # a plant is ripe after this many steps

# Entries of the feature vector: the 12 inventory counts, the four vital signs of
# the agent, whether it sleeps (0 or MAX_FEATURE_VALUE) and the daylight, which
# goes from 0 (night) to MAX_FEATURE_VALUE (full sun) and is rounded to a whole
# number, like the rest.
INVENTORY_NAMES = (
    "wood",
    "stone",
    "wood_pickaxe",
    "sapling",
    "coal",
    "iron",
    "diamond",
    "stone_pickaxe",
    "iron_pickaxe",
    "wood_sword",
    "stone_sword",
    "iron_sword",
)
VITAL_NAMES = ("health", "food", "drink", "energy")
FEATURE_NAMES = INVENTORY_NAMES + VITAL_NAMES + ("sleeping", "daylight")
NUM_FEATURES = len(FEATURE_NAMES)
MAX_FEATURE_VALUE = 9

# Channels of the network input: the one-hot terrain, the one-hot objects, the
# health and the timer of the objects, then one per feature.
NUM_CHANNELS = NUM_TERRAIN_CLASSES + NUM_OBJECT_CLASSES + 2 + NUM_FEATURES

# Actions of the homework and the Crafter actions behind them.
ACTION_NAMES = (
    "move left",
    "move right",
    "move up",
    "move down",
    "do",
    "place table",
    "make wood pickaxe",
)
NUM_ACTIONS = len(ACTION_NAMES)
_CRAFTER_ACTIONS = (1, 2, 3, 4, 5, 8, 11)

# Offsets (dx, dy) of the four headings, in the order of the first four actions.
HEADINGS = ((-1, 0), (1, 0), (0, -1), (0, 1))

GOALS = ("collect_wood", "place_table", "make_wood_pickaxe", "collect_stone")


class _InsertionOrderedSet(dict):
    """A set that iterates in the order of insertion.

    Crafter keeps the creatures of a chunk in a ``set``, which iterates in the
    order of memory addresses. Crafter picks a creature to remove from that
    order, so two runs with the same seed and the same actions could differ.
    """

    def add(self, item):
        self[item] = None

    def remove(self, item):
        del self[item]


class CrafterEnv:
    """Small Crafter world with compact observations.

    ``reset(seed=...)`` always builds the same world for the same seed.
    ``length`` is the largest number of steps of an episode; an episode also
    ends when the agent dies.
    """

    def __init__(self, length=EPISODE_LENGTH):
        self._env = crafter.Env(
            area=AREA, view=(9, 9), size=(64, 64), length=length
        )
        self._achievements = {}
        self._rewards = []
        self._make_chunks_deterministic()

    def _make_chunks_deterministic(self):
        world = self._env._world
        original_reset = world.reset

        def reset(seed=None):
            original_reset(seed)
            world._chunks = collections.defaultdict(_InsertionOrderedSet)

        world.reset = reset

    def reset(self, seed):
        """Start a new episode and return ``(maps, features)``."""
        # Crafter derives the world from ``(seed, episode number)``.
        self._env._seed = int(seed)
        self._env._episode = 0
        self._env.reset()
        info = self._info_after_noop()
        self._rewards = []
        return self._observe(info)

    def step(self, action):
        """Do one action and return ``(maps, features, done)``."""
        _, _, done, info = self._env.step(_CRAFTER_ACTIONS[int(action)])
        self._achievements = dict(info["achievements"])
        self._rewards.append(float(max(self._env._player.health, 0)))
        maps, features = self._observe(info)
        return maps, features, done

    def step_rewards(self):
        """Rewards of all steps of the current episode, as a list of floats.

        The reward of a step is the health of the agent after the step (9 at
        full health, 0 when it is dead). The sum over an episode is about the
        number of steps the agent survived times its average health, so both
        living long and staying healthy pay.
        """
        return list(self._rewards)

    def reached_goals(self):
        """Number of goals from ``GOALS`` that the agent has unlocked."""
        return sum(self._achievements.get(goal, 0) > 0 for goal in GOALS)

    def died(self):
        """Whether the agent has no health left."""
        return self._env._player.health <= 0

    def render(self, size=(216, 216)):
        """RGB picture of what the agent sees, for videos.

        Drawing the night takes noise from the random generator of the world.
        The generator is restored afterwards, so recording a video does not
        change what happens in the episode.
        """
        generator = self._env._world.random
        state = generator.get_state()
        picture = self._env.render(size)
        generator.set_state(state)
        return picture

    def _info_after_noop(self):
        _, _, _, info = self._env.step(0)
        self._achievements = dict(info["achievements"])
        return info

    def _observe(self, info):
        world = self._env._world
        player = self._env._player
        terrain = np.array(world._mat_map, dtype=np.float32)
        objects = np.zeros(AREA, dtype=np.float32)
        health = np.zeros(AREA, dtype=np.float32)
        timer = np.zeros(AREA, dtype=np.float32)
        for obj in world.objects:
            kind = _object_class(obj)
            if kind is None:
                continue
            x, y = obj.pos
            objects[x, y] = kind
            if not isinstance(obj, (crafter_objects.Player, crafter_objects.Arrow)):
                health[x, y] = min(max(obj.health, 0), MAX_FEATURE_VALUE)
            timer[x, y] = _timer(obj)
        player_x, player_y = info["player_pos"]
        layers = []
        for layer in (terrain, objects, health, timer):
            padded = np.pad(layer, VIEW_RADIUS, mode="constant", constant_values=0)
            layers.append(
                padded[player_x:player_x + VIEW_SIZE, player_y:player_y + VIEW_SIZE]
            )
        inventory = info["inventory"]
        sleeping = MAX_FEATURE_VALUE * int(player.sleeping)
        daylight = round(MAX_FEATURE_VALUE * world.daylight)
        features = np.array(
            [inventory[name] for name in INVENTORY_NAMES + VITAL_NAMES]
            + [sleeping, daylight],
            dtype=np.uint8,
        )
        return np.stack(layers), features


def _object_class(obj):
    """Value of ``obj`` in the objects layer, or ``None`` if it is not shown."""
    if isinstance(obj, crafter_objects.Cow):
        return COW
    if isinstance(obj, crafter_objects.Zombie):
        return ZOMBIE
    if isinstance(obj, crafter_objects.Skeleton):
        return SKELETON
    if isinstance(obj, crafter_objects.Arrow):
        return ARROW + HEADINGS.index(tuple(obj.facing))
    if isinstance(obj, crafter_objects.Plant):
        return RIPE_PLANT if obj.ripe else PLANT
    if isinstance(obj, crafter_objects.Player):
        return AGENT + HEADINGS.index(tuple(obj.facing))
    return None


def _timer(obj):
    """Value of ``obj`` in the timer layer, from 0 to 1."""
    if isinstance(obj, crafter_objects.Zombie):
        return obj.cooldown / ZOMBIE_COOLDOWN
    if isinstance(obj, crafter_objects.Skeleton):
        return obj.reload / SKELETON_RELOAD
    if isinstance(obj, crafter_objects.Plant):
        return min(obj.grown / PLANT_RIPE_AGE, 1.0)
    return 0.0


@single_thread()  # one action at a time: see torch_threads.single_thread
def run_episode(env, choose_action, seed, record_frames=False, max_steps=None):
    """Play one episode and return ``(reached_goals, frames)``.

    ``choose_action`` maps ``(map, features)`` to an action. ``frames`` holds a
    picture of every step when ``record_frames`` is set and is empty otherwise.
    If the agent dies, one black picture is added at the end. The episode ends
    when the agent dies, after ``max_steps`` steps if that is given, or when
    ``env`` reaches its own step limit.
    """
    maps, features = env.reset(seed)
    frames = [env.render()] if record_frames else []
    done = False
    steps = 0
    while not done and (max_steps is None or steps < max_steps):
        action = choose_action(maps, features)
        maps, features, done = env.step(action)
        steps += 1
        if record_frames:
            frames.append(env.render())
    if record_frames and env.died():
        frames.append(np.zeros_like(frames[-1]))
    return env.reached_goals(), frames


@single_thread()  # one action at a time: see torch_threads.single_thread
def rank_by_reward(env, choose_action, seeds, num_best, show_progress=True):
    """Play one episode per seed and find the episodes with the largest reward.

    The reward of an episode is the sum of the rewards of its steps, see
    ``CrafterEnv.step_rewards``.

    Parameters
    ----------
    env : CrafterEnv
        Environment whose step limit ends the episodes of agents that do not
        die.
    choose_action : callable
        Maps ``(map, features)`` to an action.
    seeds : list of int
        One episode is played in the world of every seed.
    num_best : int
        How many seeds to return.
    show_progress : bool
        Show a progress bar of the games, the time left and the best reward
        so far.

    Returns
    -------
    episode_rewards : list of numpy.ndarray
        Rewards of the steps of every episode. The length of an array is the
        number of steps the agent lived.
    died : numpy.ndarray
        Boolean array, whether the agent of every episode died.
    best_seeds : list of int
        The ``num_best`` seeds with the largest total reward, the best one
        first. Of equal rewards, the longer episode comes first, and then the
        one that comes first in ``seeds``.
    """
    episode_rewards, died = [], []
    bar = ProgressBar(len(seeds), "games", enabled=show_progress)
    for seed in seeds:
        run_episode(env, choose_action, seed)
        episode_rewards.append(np.array(env.step_rewards()))
        died.append(env.died())
        bar.update(best_reward=f"{max(rewards.sum() for rewards in episode_rewards):.2f}")
    totals = np.round([rewards.sum() for rewards in episode_rewards], 6)
    lifetimes = np.array([len(rewards) for rewards in episode_rewards])
    order = np.lexsort((np.arange(len(seeds)), -lifetimes, -totals))
    return episode_rewards, np.array(died), [seeds[i] for i in order[:num_best]]


@single_thread()  # one action at a time: see torch_threads.single_thread
def evaluate_policy(choose_action, seeds, length=VIDEO_EPISODE_LENGTH, show_progress=True):
    """Average reward and number of steps lived per game, one game per seed.

    A game lasts until the agent dies or ``length`` steps have passed. The
    reward of a game is the sum of the rewards of its steps, see
    ``CrafterEnv.step_rewards``.

    With ``show_progress`` a progress bar shows the games played, the time
    left and the mean reward so far.

    Returns
    -------
    tuple of float
        ``(mean_reward, mean_steps_lived)``.
    """
    env = CrafterEnv(length=length)
    seeds = list(seeds)
    bar = ProgressBar(len(seeds), "test games", enabled=show_progress)
    rewards, steps_lived = [], []
    for seed in seeds:
        run_episode(env, choose_action, seed)
        step_rewards = env.step_rewards()
        rewards.append(sum(step_rewards))
        steps_lived.append(len(step_rewards))
        bar.update(mean_reward=f"{np.mean(rewards):.2f}")
    return float(np.mean(rewards)), float(np.mean(steps_lived))
