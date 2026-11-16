"""REINFORCE with a baseline: learn to act from the rewards of the agent's own episodes."""

import numpy as np
import torch
from torch import nn

from . import tasks, utils


def discounted_returns(rewards, gamma):
    """Discounted return from every step of one episode.

    The return of step ``t`` is ``rewards[t] + gamma * rewards[t + 1] +
    gamma ** 2 * rewards[t + 2] + ...``, up to the end of the episode.

    Parameters
    ----------
    rewards : sequence of float
        Rewards of one episode, one per step.
    gamma : float
        Discount factor, between 0 and 1.

    Returns
    -------
    numpy.ndarray
        ``float64`` array with the same length as ``rewards``.

    Examples
    --------
    >>> discounted_returns([1.0, 0.0, 2.0], gamma=0.5)
    array([1.5, 1. , 2. ])
    """
    returns = np.zeros(len(rewards), dtype=np.float64)
    ## YOUR CODE HERE
    # Go through the episode backwards: return[t] = reward[t] + gamma * return[t + 1]
    return returns


def policy_gradient_loss(logits, actions, advantages):
    """The policy gradient loss of a batch of steps.

    The loss is minus the mean of ``log pi(action | observation) *
    advantage``: actions that went better than expected (a positive
    advantage) become more likely, actions that went worse become less
    likely.

    Parameters
    ----------
    logits : torch.Tensor
        Shape ``(N, num_actions)``, illegal actions already masked.
    actions : torch.Tensor
        Actions that were taken, integers of shape ``(N,)``.
    advantages : torch.Tensor
        Advantages of these steps, shape ``(N,)``. They are constants: no
        gradient flows into them.

    Returns
    -------
    torch.Tensor
        Scalar loss.

    Examples
    --------
    >>> logits = torch.zeros(2, 3)  # pi = 1/3 for every action
    >>> policy_gradient_loss(logits, torch.tensor([0, 1]), torch.tensor([1.0, 1.0]))
    tensor(1.0986)
    """
    loss = torch.zeros(())
    ## YOUR CODE HERE
    # log pi of the taken actions: torch.log_softmax, then gather
    return loss


def value_loss(values, returns):
    """Mean squared error between the predicted values and the returns.

    Parameters
    ----------
    values : torch.Tensor
        Values predicted by the value network, shape ``(N,)``.
    returns : torch.Tensor
        Targets of the same steps, shape ``(N,)``. No gradient flows into
        them.

    Returns
    -------
    torch.Tensor
        Scalar loss.

    Examples
    --------
    >>> value_loss(torch.tensor([1.0, 2.0]), torch.tensor([0.0, 0.0]))
    tensor(2.5000)
    """
    loss = torch.zeros(())
    ## YOUR CODE HERE
    return loss


def policy_gradient_step(
    policy,
    value_network,
    optimizer,
    inputs,
    actions,
    returns,
    legal_masks=None,
    clip_norm=1.0,
):
    """Make one gradient step of both networks on a batch of steps.

    Both networks stay in evaluation mode (given). Unlike in behavior
    cloning, the data comes from the policy itself: the games were played in
    evaluation mode, where batch normalization uses its running statistics,
    and the gradient must be the one of that same policy. In training mode
    batch normalization would use the statistics of the batch instead, a
    different policy; then the steps can push the policy anywhere (in
    Crafter it learns to always walk down).

    Your part:

        1. ``values``: the value network on the ``inputs``, shape ``(N,)``;
           the logits of the policy, with the illegal actions masked
           (``rl.utils.mask_logits``)
        2. ``advantages = returns - values``, a constant (``values.detach()``)
        3. loss: the policy gradient loss with the advantages plus the value
           loss of the values and the returns
        4. clear the gradients, backpropagate, limit the norm of the gradient
           of the parameters of both networks together to ``clip_norm``
           (``torch.nn.utils.clip_grad_norm_``), make a step of the optimizer

    Parameters
    ----------
    policy : torch.nn.Module
        Maps ``inputs`` to logits of shape ``(N, num_actions)``.
    value_network : torch.nn.Module
        Maps ``inputs`` to values of shape ``(N, 1)``.
    optimizer : torch.optim.Optimizer
        Optimizer of the parameters of both networks.
    inputs : torch.Tensor
        Encoded observations, first dimension ``N``.
    actions : numpy.ndarray or torch.Tensor
        Actions that were taken, integers of shape ``(N,)``.
    returns : numpy.ndarray or torch.Tensor
        Returns of these steps, shape ``(N,)``.
    legal_masks : numpy.ndarray, optional
        Boolean, shape ``(N, num_actions)``; ``None`` if every action is legal.
    clip_norm : float
        Maximal norm of the gradient.

    Returns
    -------
    float
        The total loss of the batch (before the step).
    """
    actions = torch.as_tensor(actions).long()
    returns = torch.as_tensor(returns).float()
    policy.eval()
    value_network.eval()
    loss = torch.zeros(())
    ## YOUR CODE HERE
    return float(loss.item())


def train_policy_gradient(
    policy,
    value_network,
    task,
    iterations,
    episodes_per_iteration,
    gamma,
    learning_rate,
    seed,
    weight_decay=0.01,
    clip_norm=1.0,
    iteration_callbacks=(),
    episode_callbacks=(),
):
    """Train ``policy`` and ``value_network`` in place with REINFORCE and a
    learned baseline.

    Given: the optimizer (AdamW for the parameters of both networks), the
    random generator of the actions, the episodes of every iteration
    (rl.tasks.sample_episodes: new worlds in every iteration) and their
    steps as one batch. Your part, for every iteration:

        1. the discounted returns of every episode, put together in one array
           in the order of the episodes
        2. normalize them: subtract their mean, divide by their standard
           deviation plus 1e-8
        3. one policy_gradient_step on all the steps of the iteration

    Parameters
    ----------
    policy : torch.nn.Module
        Maps encoded observations to logits.
    value_network : torch.nn.Module
        Maps encoded observations to values of shape ``(N, 1)``.
    task : object
        An environment of ``rl.tasks``, such as ``GoTask``.
    iterations : int
        Number of gradient steps.
    episodes_per_iteration : int
        Episodes played before every step.
    gamma : float
        Discount factor.
    learning_rate : float
        AdamW learning rate.
    seed : int
        Seed of the random choices of the actions.
    weight_decay : float
        AdamW weight decay.
    clip_norm : float
        Maximal norm of the gradient.
    iteration_callbacks : sequence of callable
        Called in order as ``callback(num_iterations, mean_return, loss)``
        after every iteration: the iterations done (1, 2, ...), the mean
        total reward of its episodes and the loss of its step.
    episode_callbacks : sequence of callable
        Called in order as ``callback(num_episodes, episode_return)`` after
        every episode, with the episodes played so far and the total reward of
        the episode.

    Returns
    -------
    list of float
        Mean total reward of the episodes of every iteration.
    """
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(
        list(policy.parameters()) + list(value_network.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    history = []
    for iteration in range(iterations):
        episodes = tasks.sample_episodes(
            task, policy, iteration, episodes_per_iteration, generator, episode_callbacks)
        inputs, actions, legal_masks = tasks.stack_episodes(task, episodes)
        loss = 0.0
        ## YOUR CODE HERE
        history.append(tasks.mean_return(episodes))
        for callback in iteration_callbacks:
            callback(iteration + 1, history[-1], loss)
    return history
