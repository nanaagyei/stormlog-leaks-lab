"""Leak 8: Detached graph fragments -- leaky version.

Calling .detach() on model outputs, re-enabling requires_grad, and
computing auxiliary losses creates orphan graph fragments. These
disconnected computation graphs hold device memory through their
intermediate tensors but are never freed by autograd because they
are not connected to any backward() call.

This is a subtle leak: developers assume .detach() "frees" memory,
but it only disconnects from the original graph. The detached tensor
still occupies device memory, and if requires_grad is re-enabled,
a new graph is built from the detached tensor onward.
"""

import torch

_fragments = []


def leaky_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    # Bug: create detached graph fragments
    # 1. Detach outputs (disconnects from model graph)
    # 2. Re-enable requires_grad (makes it a new leaf)
    # 3. Compute auxiliary loss (builds a new graph from the leaf)
    # 4. Store both the leaf and the auxiliary graph
    detached = outputs.detach().requires_grad_(True)
    aux_loss = (detached ** 2).mean()
    _fragments.append(detached)   # orphan leaf node on device
    _fragments.append(aux_loss)   # retains graph from detached onward
    _fragments.append(images.detach().clone())  # extra device copy

    return outputs, loss


def setup(model, optimizer):
    _fragments.clear()


def teardown():
    _fragments.clear()
