"""Behavior cloning: learn to balance CartPole from expert demonstrations."""

import torch
from torch import nn

from .simulators import cartpole_env


def encode_observation(observations):
    """Scale CartPole observations to a network input.

    Parameters
    ----------
    observations : numpy.ndarray
        Observations of shape ``(N, 4)``: cart position, cart velocity, pole
        angle and pole angular velocity.

    Returns
    -------
    torch.Tensor
        ``float32`` tensor of shape ``(N, 4)`` with every column divided by the
        matching entry of ``OBSERVATION_SCALE``.

    Examples
    --------
    >>> encode_observation(torch.ones(3, 4)).shape
    torch.Size([3, 4])
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement encode_observation in source/code/cartpole_imitation.py"
    )


def build_policy():
    """Create the policy network.

    Returns
    -------
    torch.nn.Module
        Maps an encoded batch of shape ``(N, 4)`` to action logits of shape
        ``(N, NUM_ACTIONS)``. A small fully connected network with two hidden
        layers is enough.
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement build_policy in source/code/cartpole_imitation.py"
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
        "Implement behavior_cloning_loss in source/code/cartpole_imitation.py"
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
        Observations of shape ``(N, 4)``.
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
    raise NotImplementedError(
        "Implement train_policy in source/code/cartpole_imitation.py"
    )


def select_action(policy, observation):
    """Return the most likely action of ``policy`` for one observation."""
    with torch.no_grad():
        logits = policy(encode_observation(observation[None]))
    return int(logits.argmax(dim=-1))
