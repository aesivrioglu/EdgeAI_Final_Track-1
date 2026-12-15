"""Structured channel pruning with a dependency graph.

blocks.py     the C3k2 block in a form that Torch-Pruning can trace.
channels.py   which layers are protected, and the pruning itself.
batchnorm.py  new batch-normalization statistics for the pruned model.
trainer.py    a trainer that keeps the pruned layers.
steps.py      the chain of notebook 04: prune a step, fine-tune, repeat.
"""
