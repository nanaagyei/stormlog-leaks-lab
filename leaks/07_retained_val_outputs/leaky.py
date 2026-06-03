"""Leak 7: Retained validation outputs -- leaky version.

Running an extra forward pass every batch WITHOUT torch.no_grad() and
storing the results in an unbounded list. The autograd graph stays alive
through the retained output references because no_grad() was not used,
so PyTorch keeps the entire computation graph in memory for potential
backward() calls that never come.

This pattern appears when developers add inline validation or logging
during training -- "just run the model again to check predictions" --
without realizing that the graph stays alive.
"""

import torch

_val_cache = []


def leaky_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    # Bug: run an extra forward WITHOUT no_grad, store results.
    # The autograd graph for this forward pass stays alive because
    # val_out still has grad_fn attached.
    val_out = model(images)
    _val_cache.append(val_out)  # graph alive through grad_fn
    _val_cache.append(images.clone())  # extra device copy

    return outputs, loss


def setup(model, optimizer):
    _val_cache.clear()


def teardown():
    _val_cache.clear()
