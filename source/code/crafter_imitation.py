"""Behavior cloning: learn to play small Crafter from expert demonstrations."""

import torch
from torch import nn

from .simulators import crafter_env


def encode_observation(maps, features):
    """Turn Crafter observations into an image-like network input.

    Parameters
    ----------
    maps : numpy.ndarray
        Float maps of shape ``(N, NUM_MAP_LAYERS, 9, 9)``: layer 0 holds the
        terrain (whole numbers ``0 .. NUM_TERRAIN_CLASSES - 1``), layer 1 the
        objects in the cells (whole numbers ``0 .. NUM_OBJECT_CLASSES - 1``),
        layer 2 their health (whole numbers ``0 .. MAX_FEATURE_VALUE``) and
        layer 3 their timers (numbers from 0 to 1).
    features : numpy.ndarray
        Inventory counts, vital signs, sleeping flag and daylight, shape
        ``(N, NUM_FEATURES)``, each from 0 to ``MAX_FEATURE_VALUE``.

    Returns
    -------
    torch.Tensor
        ``float32`` tensor of shape ``(N, NUM_CHANNELS, 9, 9)``. The channels
        are, in this order: the one-hot terrain (``NUM_TERRAIN_CLASSES``
        channels, channel ``c`` is 1 where the terrain is ``c``), the one-hot
        objects (``NUM_OBJECT_CLASSES`` channels), the health layer divided by
        ``MAX_FEATURE_VALUE`` (1 channel), the timer layer as it is (1 channel),
        and every feature divided by ``MAX_FEATURE_VALUE``, repeated in all 81
        cells.

    Examples
    --------
    >>> encode_observation(
    ...     torch.zeros(2, 4, 9, 9),
    ...     torch.zeros(2, 18, dtype=torch.uint8),
    ... ).shape
    torch.Size([2, 47, 9, 9])
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement encode_observation in source/code/crafter_imitation.py"
    )


def build_policy():
    """Create the policy network.

    Returns
    -------
    torch.nn.Module
        Maps an encoded batch of shape ``(N, NUM_CHANNELS, 9, 9)`` to action
        logits of shape ``(N, NUM_ACTIONS)``. The map is a small image, so a
        few 3x3 convolutions with padding followed by one linear layer work
        well.
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement build_policy in source/code/crafter_imitation.py"
    )


def behavior_cloning_loss(logits, actions):
    """Cross-entropy between predicted action logits and expert actions.

    Parameters
    ----------
    logits : torch.Tensor
        Shape ``(N, NUM_ACTIONS)``.
    actions : torch.Tensor
        Expert actions, integer tensor of shape ``(N,)``.

    Returns
    -------
    torch.Tensor
        Scalar loss, the mean over the batch.
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement behavior_cloning_loss in source/code/crafter_imitation.py"
    )


def train_policy(
    policy,
    maps,
    features,
    actions,
    epochs,
    batch_size,
    learning_rate,
    seed,
    epoch_callback=None,
):
    """Train ``policy`` in place with behavior cloning.

    Every epoch visits all demonstrations once, in a random order that depends
    only on ``seed``, in mini-batches of ``batch_size``. Create
    ``generator = torch.Generator().manual_seed(seed)`` once and draw a new
    ``torch.randperm(len(maps), generator=generator)`` in every epoch, so that
    loss histories can be compared. Use the AdamW optimizer with ``weight_decay=0.01``, clip the norm of
    the gradient to 1 before every step with
    ``torch.nn.utils.clip_grad_norm_`` and use ``behavior_cloning_loss``.

    Parameters
    ----------
    policy : torch.nn.Module
        Network from ``build_policy``.
    maps : numpy.ndarray
        Float maps of shape ``(N, NUM_MAP_LAYERS, 9, 9)``.
    features : numpy.ndarray
        Inventory counts, vital signs, sleeping flag and daylight, shape
        ``(N, NUM_FEATURES)``.
    actions : numpy.ndarray
        Expert actions, shape ``(N,)``.
    epochs, batch_size : int
        Number of passes over the data and mini-batch size.
    learning_rate : float
        AdamW learning rate.
    seed : int
        Seed of the shuffling.
    epoch_callback : callable, optional
        If given, call ``epoch_callback(num_epochs)`` after every epoch, where
        ``num_epochs`` is the number of epochs finished so far (1, 2, ...).
        The notebook uses it to keep copies of the policy while it trains.

    Returns
    -------
    list of float
        Mean training loss of every epoch.
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement train_policy in source/code/crafter_imitation.py"
    )


def select_action(policy, maps, features):
    """Return the most likely action of ``policy`` for one observation."""
    with torch.no_grad():
        logits = policy(encode_observation(maps[None], features[None]))
    return int(logits.argmax(dim=-1))
