"""Leak 4: Autocast scope too narrow -- leaky version.

When torch.autocast wraps only the forward pass but not the loss
computation and backward pass, intermediate tensors may be created
in FP32 outside the autocast scope. The FP16 copies from inside
the scope and the FP32 copies from outside both remain in memory.

Additionally, we capture intermediate activations outside the scope
to amplify the memory difference.
"""

_intermediates = []


def leaky_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)

    # Bug: autocast scope too narrow -- only wraps forward pass
    with torch.autocast(device_type="mps", dtype=torch.float16):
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


import torch
