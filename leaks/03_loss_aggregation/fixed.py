"""Leak 3: Loss aggregation without .item() -- fixed version.

The fix: call .item() to convert the loss to a Python float before
accumulating. This severs the connection to the autograd graph and
copies a single scalar to CPU memory.

    running_loss += loss.item()  # Python float, no graph reference

If you remember nothing else from this repo, remember this one.
"""

_running_loss = 0.0


def fixed_train_step(model, images, labels, criterion, optimizer):
    global _running_loss
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    # Fix: .item() converts to Python float, severs the autograd graph
    _running_loss += loss.item()

    return outputs, loss


def setup(model, optimizer):
    global _running_loss
    _running_loss = 0.0


def teardown():
    global _running_loss
    _running_loss = 0.0
