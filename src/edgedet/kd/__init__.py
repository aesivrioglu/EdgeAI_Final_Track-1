"""Knowledge distillation.

The training uses the distillation that is built into Ultralytics. A run gets
a teacher through `Run(teacher=...)`, see `edgedet.train`.

distill.py reads the run from configs/kd.yaml.
loss.py writes the loss out step by step, so that the paper can state it.
"""
