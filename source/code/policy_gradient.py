"""REINFORCE with a baseline: learn to act from the rewards of the agent's own episodes."""

import numpy as np
import torch

from . import pg_tasks


def discounted_returns(rewards, gamma):
    """Discounted return from every step of one episode.

    The return of step ``t`` is ``rewards[t] + gamma * rewards[t + 1] +
    gamma ** 2 * rewards[t + 2] + ...``.

    Parameters
    ----------
    rewards : sequence of float
        Rewards of one episode, one per step.
    gamma : float
        Discount factor.

    Returns
    -------
    numpy.ndarray
        ``float64`` array with the same length as ``rewards``.

    Examples
    --------
    >>> discounted_returns([1.0, 0.0, 2.0], gamma=0.5)
    array([1.5, 1. , 2. ])
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement discounted_returns in source/code/policy_gradient.py"
    )


def policy_gradient_loss(logits, actions, advantages):
    """The policy gradient loss of a batch of steps.

    The loss is minus the mean of ``log pi(action | observation) * advantage``:
    actions that did better than expected become more likely, actions that did
    worse than expected become less likely.

    Parameters
    ----------
    logits : torch.Tensor
        Shape ``(N, num_actions)``.
    actions : torch.Tensor
        Actions that were taken, integer tensor of shape ``(N,)``.
    advantages : torch.Tensor
        Advantages of these steps, shape ``(N,)``. They are constants: no
        gradient flows into them.

    Returns
    -------
    torch.Tensor
        Scalar loss.
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement policy_gradient_loss in source/code/policy_gradient.py"
    )


def value_loss(values, returns):
    """Mean squared error between the predicted values and the returns.

    Parameters
    ----------
    values : torch.Tensor
        Values predicted by the value network, shape ``(N,)``.
    returns : torch.Tensor
        Returns of the same steps, shape ``(N,)``. They are targets: no
        gradient flows into them.

    Returns
    -------
    torch.Tensor
        Scalar loss.
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement value_loss in source/code/policy_gradient.py"
    )


def policy_gradient_step(policy, value_network, optimizer, inputs, actions, returns):
    """Make one gradient step on a batch of steps.

    The value network predicts what return to expect from every observation.
    The advantage of a step is its return minus this prediction: how much
    better the step went than expected. The step uses the policy gradient loss
    with the advantages (the prediction is a constant there: use ``detach``)
    plus the value loss. Before the step, clip the norm of the gradient of the
    parameters of both networks together to 1 with
    ``torch.nn.utils.clip_grad_norm_``.

    Parameters
    ----------
    policy : torch.nn.Module
        Maps ``inputs`` to logits.
    value_network : torch.nn.Module
        Maps ``inputs`` to values of shape ``(N, 1)``.
    optimizer : torch.optim.Optimizer
        Optimizer of the parameters of both networks.
    inputs : torch.Tensor
        Encoded observations, first dimension ``N``.
    actions : numpy.ndarray
        Actions that were taken, shape ``(N,)``.
    returns : numpy.ndarray
        Returns of these steps, shape ``(N,)``.

    Returns
    -------
    float
        The value of the total loss before the step.
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement policy_gradient_step in source/code/policy_gradient.py"
    )


def train_policy_gradient(
    policy,
    value_network,
    task,
    iterations,
    episodes_per_iteration,
    gamma,
    learning_rate,
    seed,
):
    """Train ``policy`` and ``value_network`` in place with REINFORCE and a
    learned baseline.

    Every iteration plays ``episodes_per_iteration`` episodes with
    ``pg_tasks.sample_episode``, then makes one step on all their steps at once.
    Episode number ``k`` of iteration ``i`` uses the seed ``i *
    episodes_per_iteration + k``. Create ``generator =
    torch.Generator().manual_seed(seed)`` once and pass it to every
    ``sample_episode`` call. Use one AdamW optimizer (``weight_decay=0.01``) for the parameters of both
    networks. Before the step, normalize the returns of all steps of the
    iteration: subtract their mean and divide by their standard deviation plus
    ``1e-8``.

    Parameters
    ----------
    policy : torch.nn.Module
        Network that maps encoded observations to logits.
    value_network : torch.nn.Module
        Network that maps encoded observations to values of shape ``(N, 1)``.
    task : object
        One of the tasks of ``pg_tasks``.
    iterations, episodes_per_iteration : int
        Number of steps and number of episodes played before each step.
    gamma : float
        Discount factor.
    learning_rate : float
        AdamW learning rate.
    seed : int
        Seed of the action sampling.

    Returns
    -------
    list of float
        Average total reward of the episodes of every iteration.
    """
    ## YOUR CODE HERE
    raise NotImplementedError(
        "Implement train_policy_gradient in source/code/policy_gradient.py"
    )
