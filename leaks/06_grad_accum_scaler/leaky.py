"""Leak 6: Gradient accumulation with wrong scaler step -- leaky version.

In mixed precision training with gradient accumulation, the GradScaler
must only call step() and update() at accumulation boundaries (every K
micro-batches). Calling them every micro-batch defeats accumulation and
causes the scaler to retain stale internal state. Combined with an
unbounded list of scaled loss references, this leaks device memory.

On CUDA, GradScaler is essential for stable FP16 training. On MPS,
GradScaler support varies by PyTorch version -- this leak gracefully
falls back to standard autocast if GradScaler is unavailable.
"""

import torch

_scaler = None
_scaled_losses = []
_ACCUM_STEPS = 4


def leaky_train_step(model, images, labels, criterion, optimizer):
    global _scaler
    device_type = images.device.type

    with torch.autocast(device_type=device_type, dtype=torch.float16):
        outputs = model(images)
        loss = criterion(outputs, labels) / _ACCUM_STEPS

    if _scaler is not None:
        # Bug: scale, step, and update EVERY micro-batch instead of
        # every _ACCUM_STEPS. This also clears gradients too early,
        # defeating the purpose of accumulation.
        scaled = _scaler.scale(loss)
        scaled.backward()
        _scaler.step(optimizer)
        _scaler.update()
        optimizer.zero_grad(set_to_none=True)

        # Bug: retain references to scaled loss tensors on device
        _scaled_losses.append(scaled.detach())
        _scaled_losses.append(outputs.detach().clone())
    else:
        # Fallback for backends without GradScaler (some MPS versions)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        _scaled_losses.append(loss.detach())
        _scaled_losses.append(outputs.detach().clone())

    return outputs, loss * _ACCUM_STEPS


def setup(model, optimizer):
    global _scaler
    _scaled_losses.clear()
    try:
        _scaler = torch.amp.GradScaler()
        # Test that scaler works on this device
        test_loss = torch.tensor(1.0, device=next(model.parameters()).device, requires_grad=True)
        _scaler.scale(test_loss)
    except Exception:
        _scaler = None
        print("  [leak_06] GradScaler not available on this device, using fallback")


def teardown():
    global _scaler
    _scaled_losses.clear()
    _scaler = None
