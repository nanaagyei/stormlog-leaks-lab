# Leak 7: Retained Validation Outputs

## The bug

Every training batch runs an extra forward pass to check predictions
("inline validation"). The forward pass is run WITHOUT `torch.no_grad()`,
so PyTorch builds a full autograd graph. The output tensor, which has a
`grad_fn` pointing back through the entire model, is appended to an
unbounded list.

The autograd graph for each extra forward pass stays alive as long as
any tensor with a `grad_fn` referencing it exists. After 78 batches
per epoch (10k samples / 128 batch size), 390 forward-pass graphs
accumulate across 5 epochs.

## Why it happens in practice

- Adding quick "validation checks" during training for debugging
- Logging model predictions without wrapping in `no_grad()`
- Storing outputs for later analysis without detaching from the graph

## The fix

1. Wrap evaluation forward passes in `torch.no_grad()` -- prevents
   graph construction entirely
2. Extract scalar metrics with `.item()` -- converts to Python float
3. If you need tensor outputs, call `.detach().cpu()` before storing

## Cross-platform behavior

Autograd graph retention is framework-level (not device-specific), so
this leak should be visible on both MPS and CUDA. However, the amount
of device memory consumed depends on how each backend manages the
intermediate activation tensors in the graph.
