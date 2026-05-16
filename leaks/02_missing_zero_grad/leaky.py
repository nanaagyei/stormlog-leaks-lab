"""Leak 2: Missing zero_grad -- leaky version.

Without zero_grad, gradients accumulate across batches. On MPS, the gradient
buffers are allocated once and reused, so the raw buffer size doesn't grow.
To make the leak measurable, we store gradient-norm-proportional tensors
on the device, simulating real-world code that logs or inspects gradients
without cleaning up references.

The key insight: missing zero_grad doesn't just waste computation (stale
gradients corrupt the update direction), it also keeps references alive
that prevent the allocator from reclaiming memory.
"""

_aux_tensors = []


def leaky_train_step(model, images, labels, criterion, optimizer):
    # Bug: no zero_grad -- gradients accumulate
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()

    # Amplify: store gradient-norm-proportional tensors on device.
    # This simulates real-world code that inspects/logs gradients
    # without detaching, keeping device memory pinned.
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item()
    size = max(1, int(total_norm * 10))
    _aux_tensors.append(images.new_zeros(size, 512))

    optimizer.step()
    return outputs, loss


def setup(model, optimizer):
    _aux_tensors.clear()


def teardown():
    _aux_tensors.clear()
