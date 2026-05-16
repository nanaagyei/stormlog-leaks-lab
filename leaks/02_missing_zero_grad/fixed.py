"""Leak 2: Missing zero_grad -- fixed version.

The fix is straightforward: call optimizer.zero_grad(set_to_none=True)
at the start of each step.

set_to_none=True is preferred over set_to_none=False (the default) because:
  - False: zeros the gradient tensors in-place (memory stays allocated)
  - True: sets .grad to None (memory can be freed, re-allocated on demand)

The second form saves memory when gradients have varying sparsity patterns.
"""


def fixed_train_step(model, images, labels, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    return outputs, loss


def setup(model, optimizer):
    pass


def teardown():
    pass
