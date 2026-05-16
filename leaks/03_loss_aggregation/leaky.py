"""Leak 3: Retaining device tensors for logging -- leaky version.

A common pattern: storing per-batch outputs or intermediate tensors
on the device for later analysis ("I'll compute epoch-level metrics
at the end"). Each retained tensor stays in MPS memory, and after
hundreds of batches, the accumulated cost is massive.

The fix is trivial: call .cpu() or .item() before storing, or
compute your metric inline and store only the scalar.
"""

import torch

_epoch_outputs = []


def leaky_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    # Bug: retain full output tensor on device for "end-of-epoch analysis"
    # Each is [batch_size, 10] but we also clone the input features
    # to simulate retaining activations for debugging
    _epoch_outputs.append(outputs.detach().clone())
    _epoch_outputs.append(images.detach().clone())  # [128, 3, 32, 32] = 1.5 MB each

    return outputs, loss


def setup(model, optimizer):
    _epoch_outputs.clear()


def teardown():
    _epoch_outputs.clear()
