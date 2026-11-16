"""Behavior cloning: learn to play 9x9 Go from expert demonstrations."""

import numpy as np
import torch
from torch import nn

from .simulators import go_env


def encode_observation(boards):
    """Turn Go boards into an image-like network input.

    Parameters
    ----------
    boards : numpy.ndarray
        Integer boards of shape ``(N, 9, 9)`` with values
        ``0 .. NUM_BOARD_CLASSES - 1``.

    Returns
    -------
    torch.Tensor
        ``float32`` tensor of shape ``(N, NUM_BOARD_CLASSES, 9, 9)`` where
        channel ``c`` is 1 where the point holds the value ``c`` and 0
        otherwise.

    Examples
    --------
    >>> encode_observation(torch.zeros(2, 9, 9, dtype=torch.uint8)).shape
    torch.Size([2, 4, 9, 9])
    """
    ## YOUR CODE HERE
    raise NotImplementedError("Implement encode_observation in source/code/go_imitation.py")


def build_policy():
    """Create the policy network.

    Returns
    -------
    torch.nn.Module
        Maps an encoded batch of shape ``(N, 4, 9, 9)`` to action logits of
        shape ``(N, NUM_ACTIONS)``: one per point of the board, then pass. The
        board is a small image, so a few 3x3 convolutions with padding followed
        by one linear layer work well.
    """
    ## YOUR CODE HERE
    raise NotImplementedError("Implement build_policy in source/code/go_imitation.py")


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
        "Implement behavior_cloning_loss in source/code/go_imitation.py"
    )


def train_policy(
    policy,
    boards,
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
    ``torch.randperm(len(boards), generator=generator)`` in every epoch, so that
    loss histories can be compared. Use the AdamW optimizer with ``weight_decay=0.01``, clip the norm of
    the gradient to 1 before every step with
    ``torch.nn.utils.clip_grad_norm_`` and use ``behavior_cloning_loss``.

    Parameters
    ----------
    policy : torch.nn.Module
        Network from ``build_policy``.
    boards : numpy.ndarray
        Integer boards of shape ``(N, 9, 9)``.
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
    raise NotImplementedError("Implement train_policy in source/code/go_imitation.py")


def select_action(policy, board):
    """Return the most likely legal action of ``policy`` for one board."""
    with torch.no_grad():
        logits = policy(encode_observation(board[None]))[0]
    illegal = torch.as_tensor(~go_env.legal_mask(board))
    logits[illegal] = -np.inf
    return int(logits.argmax())
