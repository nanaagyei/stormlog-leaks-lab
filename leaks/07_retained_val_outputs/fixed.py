"""Leak 7: Retained validation outputs -- fixed version.

The fix: use torch.no_grad() for any forward pass whose gradients are
not needed. Extract scalar metrics with .item() or move to CPU with
.cpu() before storing.
"""

import torch

_running_val_loss = 0.0
_val_count = 0


def fixed_train_step(model, images, labels, criterion, optimizer):
    global _running_val_loss, _val_count

    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    # Fix: no_grad prevents graph construction, .item() severs device ref
    with torch.no_grad():
        val_out = model(images)
        val_loss = criterion(val_out, labels)
        _running_val_loss += val_loss.item()
        _val_count += 1

    return outputs, loss


def setup(model, optimizer):
    global _running_val_loss, _val_count
    _running_val_loss = 0.0
    _val_count = 0


def teardown():
    global _running_val_loss, _val_count
    _running_val_loss = 0.0
    _val_count = 0
