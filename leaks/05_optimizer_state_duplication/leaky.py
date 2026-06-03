"""Leak 5: Optimizer state duplication -- leaky version.

Creating throwaway Adam optimizers without cleaning up the old ones.
Each Adam instance allocates two device tensors per parameter (exp_avg
and exp_avg_sq). For ResNet-18 (~11M params), each optimizer holds
~88 MB of moment buffers on device. Stashing old optimizers in a list
causes unbounded memory growth.

This pattern appears in practice when experimenting with optimizer
hyperparameters mid-training, or when re-creating optimizers inside
a training loop (e.g. per-epoch learning rate schedules implemented
by constructing a new optimizer instead of using a scheduler).
"""

import torch

_stale_optimizers = []


def leaky_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    # Bug: create a throwaway Adam optimizer every 20 batches.
    # Adam allocates exp_avg + exp_avg_sq per parameter on first step.
    # The old optimizer is stashed, keeping its device buffers alive.
    if not hasattr(model, "_leak_batch_counter"):
        model._leak_batch_counter = 0
    model._leak_batch_counter += 1

    if model._leak_batch_counter % 20 == 0:
        throwaway = torch.optim.Adam(model.parameters(), lr=0.001)
        # Force moment buffer allocation by running a step
        throwaway.zero_grad()
        dummy_loss = criterion(model(images), labels)
        dummy_loss.backward()
        throwaway.step()
        _stale_optimizers.append(throwaway)

    return outputs, loss


def setup(model, optimizer):
    _stale_optimizers.clear()
    model._leak_batch_counter = 0


def teardown():
    _stale_optimizers.clear()
