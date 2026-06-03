"""Leak 6: Gradient accumulation with wrong scaler step -- fixed version.

The fix: only call scaler.step() and scaler.update() at accumulation
boundaries (every K micro-batches). Call optimizer.zero_grad() after
scaler.update(), not before. Do not retain references to scaled losses.
"""

import torch

_scaler = None
_ACCUM_STEPS = 4
_micro_step = 0


def fixed_train_step(model, images, labels, criterion, optimizer):
    global _scaler, _micro_step
    device_type = images.device.type

    with torch.autocast(device_type=device_type, dtype=torch.float16):
        outputs = model(images)
        loss = criterion(outputs, labels) / _ACCUM_STEPS

    if _scaler is not None:
        _scaler.scale(loss).backward()

        _micro_step += 1
        # Fix: only step at accumulation boundaries
        if _micro_step % _ACCUM_STEPS == 0:
            _scaler.step(optimizer)
            _scaler.update()
            optimizer.zero_grad(set_to_none=True)
    else:
        loss.backward()
        _micro_step += 1
        if _micro_step % _ACCUM_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return outputs, loss * _ACCUM_STEPS


def setup(model, optimizer):
    global _scaler, _micro_step
    _micro_step = 0
    try:
        _scaler = torch.amp.GradScaler()
        test_loss = torch.tensor(1.0, device=next(model.parameters()).device, requires_grad=True)
        _scaler.scale(test_loss)
    except Exception:
        _scaler = None
        print("  [leak_06_fixed] GradScaler not available on this device, using fallback")


def teardown():
    global _scaler, _micro_step
    _scaler = None
    _micro_step = 0
