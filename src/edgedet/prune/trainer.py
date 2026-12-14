"""A trainer for models whose layers were changed after they were built."""

from __future__ import annotations

from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer


class KeepModelTrainer(DetectionTrainer):
    """Trains the model object it is given.

    The stock trainer builds a new model from the YAML description and copies
    the weights whose shapes fit. After pruning or factorization the YAML no
    longer describes the model, so the changed layers would be replaced by
    untrained ones of the original size. Every way into a training (a new run,
    a continued run, the worker processes of a multi-GPU run) passes through
    `get_model`, so this is the only method that has to change.
    """

    def get_model(self, cfg=None, weights=None, verbose=True):
        if not isinstance(weights, nn.Module):
            raise ValueError("KeepModelTrainer needs the model object. Start the run from a saved model file.")
        classes = weights.model[-1].nc
        if classes != self.data["nc"]:
            raise ValueError(f"The model predicts {classes} classes but the dataset has {self.data['nc']}.")
        # A model read from a checkpoint is frozen. The stock trainer would unfreeze it with one warning per layer.
        for parameter in weights.parameters():
            if parameter.is_floating_point():
                parameter.requires_grad_(True)
        return self.set_model_names_for_load(weights)
