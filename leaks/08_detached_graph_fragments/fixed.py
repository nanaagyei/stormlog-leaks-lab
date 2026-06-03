"""Leak 8: Detached graph fragments -- fixed version.

The fix: compute auxiliary metrics with torch.no_grad() and extract
scalars with .item(). Never re-enable requires_grad on detached
tensors unless you intend to call backward() on them.
"""

import torch

_aux_metric_sum = 0.0
_aux_count = 0


def fixed_train_step(model, images, labels, criterion, optimizer):
    global _aux_metric_sum, _aux_count

    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    # Fix: no_grad + .item() for auxiliary metrics
    with torch.no_grad():
        aux_metric = (outputs ** 2).mean().item()
        _aux_metric_sum += aux_metric
        _aux_count += 1

    return outputs, loss


def setup(model, optimizer):
    global _aux_metric_sum, _aux_count
    _aux_metric_sum = 0.0
    _aux_count = 0


def teardown():
    global _aux_metric_sum, _aux_count
    _aux_metric_sum = 0.0
    _aux_count = 0
