"""Leak 5: Optimizer state duplication -- fixed version.

Use a single optimizer for the entire training run. If you need to
change hyperparameters, use a learning rate scheduler or modify
optimizer.param_groups in-place instead of creating a new optimizer.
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
