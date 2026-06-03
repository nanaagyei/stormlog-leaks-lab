"""Leak 4: Autocast scope too narrow -- fixed version.

The fix: wrap the entire forward + loss + backward in a single autocast
scope. All intermediate tensors stay in FP16, and no external references
to intermediate activations are kept.
"""

import torch


def fixed_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)

    # Fix: single autocast scope covers forward + loss + backward
    device_type = images.device.type
    with torch.autocast(device_type=device_type, dtype=torch.float16):
        outputs = model(images)
        loss = criterion(outputs, labels)

    # No intermediate capture
    loss.backward()
    optimizer.step()
    return outputs, loss


def setup(model, optimizer):
    pass


def teardown():
    pass
