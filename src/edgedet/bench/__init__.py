"""Accuracy, size, latency, memory and energy measurements.

accuracy.py  mAP on one split, in total and for each image source, through both detection heads.
size.py      parameters, GFLOPs and storage of a model, as trained and as deployed.
export.py    ONNX files and TensorRT engines for the runtimes.
latency.py   one measurement: the timed loop and the GPU readings.
measure.py   runs one measurement in a process of its own.
run.py       the benchmark of notebook 07: every model in every runtime.

feature_checks.py and train_timing.py belong to notebook 00.
"""
