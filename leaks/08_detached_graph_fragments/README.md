# Leak 8: Detached Graph Fragments

## The bug

Model outputs are detached from the autograd graph, then
`requires_grad_(True)` is called on the detached tensor, making it a
new leaf node. An auxiliary loss is computed from this leaf, building
a new (orphan) computation graph. Both the leaf tensor and the
auxiliary loss are stored in an unbounded list.

Each batch adds:
- A detached output tensor `[128, 10]` with `requires_grad=True`
- An auxiliary loss scalar with a `grad_fn` pointing back to the leaf
- A clone of the input images `[128, 3, 32, 32]`

The orphan graphs are never used for backward() and never freed.

## Why it happens in practice

- Computing auxiliary losses or metrics on detached outputs
- Building secondary objectives (contrastive loss, regularization)
  from detached features without proper cleanup
- Assuming `.detach()` frees GPU memory (it does NOT -- it only
  disconnects from the original graph)

## The fix

Use `torch.no_grad()` for any computation whose gradients are not
needed. Extract scalar results with `.item()`. Never call
`.requires_grad_(True)` on a detached tensor unless you plan to
call `.backward()` on the result.

## Cross-platform behavior

Graph fragment retention is framework-level, so this leak should be
equally visible on MPS and CUDA. The key insight is that `.detach()`
is NOT a memory safety guarantee -- detached tensors still occupy
device memory as long as a Python reference exists.
