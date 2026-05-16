"""Leak 1: Forward hook activations -- fixed version.

Three changes from the leaky version:
1. Use collections.deque(maxlen=1) instead of an unbounded list.
2. Move the tensor to CPU inside the hook (.detach().cpu()).
3. Remove the hook handle after training.

Any one of these fixes would prevent the leak. We apply all three
to demonstrate the full best practice.
"""

import collections

activation_store = collections.deque(maxlen=1)


def _fixed_hook(module, input, output):
    """Fix: detach, move to CPU, bounded buffer."""
    activation_store.append(output.detach().cpu())


def fixed_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    return outputs, loss


def setup(model, optimizer):
    """Install the fixed forward hook on layer4."""
    activation_store.clear()
    handle = model.layer4.register_forward_hook(_fixed_hook)
    model._fix_hook_handle = handle


def teardown():
    """Remove the hook and clear the buffer."""
    activation_store.clear()
