"""Leak 1: Forward hook activations -- leaky version.

A forward hook on layer4 appends the full activation tensor to a list.
The list grows unbounded across training steps. Each batch adds ~512 x 4 x 4
floats (32 KB per sample in the batch) that stay on MPS memory forever.

The key misunderstanding: calling .detach() does NOT move the tensor off the
device. It only disconnects it from the autograd graph. The tensor stays on
MPS and the list holds a reference, preventing garbage collection.
"""

activation_store = []


def _leaky_hook(module, input, output):
    """Bug: detach but keep on device, append to unbounded list."""
    activation_store.append(output.detach())


def leaky_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    return outputs, loss


def setup(model, optimizer):
    """Install the leaky forward hook on layer4."""
    activation_store.clear()
    handle = model.layer4.register_forward_hook(_leaky_hook)
    # Store handle so teardown can remove it (but the leak is the list, not the hook)
    model._leak_hook_handle = handle


def teardown():
    """Clean up for fairness in memory measurement."""
    activation_store.clear()
