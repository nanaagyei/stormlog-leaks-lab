"""Leak 4: Autocast scope too narrow -- leaky version.

When torch.autocast wraps only the forward pass, intermediates
captured outside the scope are stored in FP32. The leak here is
the unbounded _intermediates list that retains both model outputs
and input clones across every batch. The narrow autocast scope is
the realistic mistake (people scope it too tightly when debugging
loss scaling issues), and the unbounded retention is the mechanism
that actually exhausts memory.
"""

import torch

_intermediates = []


def leaky_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)

    # Bug: autocast scope too narrow -- only wraps forward pass
    device_type = images.device.type
    with torch.autocast(device_type=device_type, dtype=torch.float16):
        outputs = model(images)

    # Outside autocast: loss computed in FP32, intermediates captured in FP32
    loss = criterion(outputs.float(), labels)

    # Capture intermediates outside autocast (FP32 copies retained)
    _intermediates.append(outputs.detach())
    _intermediates.append(images.detach().clone())

    loss.backward()
    optimizer.step()
    return outputs, loss


def setup(model, optimizer):
    _intermediates.clear()


def teardown():
    _intermediates.clear()
