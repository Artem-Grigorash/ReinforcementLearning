"""Behavior cloning: learn to move in FourRooms from expert demonstrations."""

import torch
from torch import nn

from .simulators import minigrid_env


def encode_observation(observations):
    """Turn integer grid observations into one-hot network input.

    Parameters
    ----------
    observations : numpy.ndarray
        Integer maps of shape ``(N, 19, 19)`` with values
        ``0 .. NUM_OBSERVATION_CLASSES - 1``.

    Returns
    -------
    torch.Tensor
        ``float32`` tensor of shape ``(N, 14, 19, 19)`` where channel ``c`` of
        a cell is 1 if the cell holds value ``c`` and 0 otherwise.

    Examples
    --------
    >>> encode_observation(torch.zeros(2, 19, 19, dtype=torch.uint8)).shape
    torch.Size([2, 14, 19, 19])
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement encode_observation in source/code/imitation.py"
    )


def build_policy():
    """Create the policy network.

    Returns
    -------
    torch.nn.Module
        Maps an encoded batch of shape ``(N, 14, 19, 19)`` to action logits of
        shape ``(N, 3)``: turn left, turn right, move forward.
    """
    ## YOUR CODE HERE
    raise NotImplementedError("Implement build_policy in source/code/imitation.py")


def behavior_cloning_loss(logits, actions):
    """Cross-entropy between predicted action logits and expert actions.

    Parameters
    ----------
    logits : torch.Tensor
        Shape ``(N, 3)``.
    actions : torch.Tensor
        Expert actions, integer tensor of shape ``(N,)``.

    Returns
    -------
    torch.Tensor
        Scalar loss, the mean over the batch.
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement behavior_cloning_loss in source/code/imitation.py"
    )


def train_policy(
    policy, observations, actions, epochs, batch_size, learning_rate, seed
):
    """Train ``policy`` in place with behavior cloning.

    Every epoch visits all demonstrations once, in a random order that depends
    only on ``seed``, in mini-batches of ``batch_size``. Create
    ``generator = torch.Generator().manual_seed(seed)`` once and draw a new
    ``torch.randperm(len(observations), generator=generator)`` in every epoch,
    so that loss histories can be compared. Use the AdamW optimizer with ``weight_decay=0.01``, clip the norm of
    the gradient to 1 before every step with
    ``torch.nn.utils.clip_grad_norm_`` and use ``behavior_cloning_loss``.

    Parameters
    ----------
    policy : torch.nn.Module
        Network from ``build_policy``.
    observations : numpy.ndarray
        Integer maps of shape ``(N, 19, 19)``.
    actions : numpy.ndarray
        Expert actions, shape ``(N,)``.
    epochs, batch_size : int
        Number of passes over the data and mini-batch size.
    learning_rate : float
        AdamW learning rate.
    seed : int
        Seed of the shuffling.

    Returns
    -------
    list of float
        Mean training loss of every epoch.
    """
    ## YOUR CODE HERE
    raise NotImplementedError("Implement train_policy in source/code/imitation.py")


def select_action(policy, observation):
    """Return the most likely action of ``policy`` for one ``(19, 19)`` map."""
    with torch.no_grad():
        logits = policy(encode_observation(observation[None]))
    return int(logits.argmax(dim=-1))
