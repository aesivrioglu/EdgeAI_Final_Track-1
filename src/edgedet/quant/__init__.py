"""Quantization-aware training with learned step sizes (LSQ).

lsq.py       the quantizer and the convolution that uses it.
model.py     put the quantizers into a detector and set their first steps.
variants.py  the runs of notebook 06: quantize at a pair of bit widths, then fine-tune.

An 8-bit model needs no export code of its own. Outside training a quantizer
calls the PyTorch function that the ONNX export writes as a QuantizeLinear and
a DequantizeLinear node, so the usual export of Ultralytics gives a Q/DQ graph
that TensorRT and ONNX Runtime execute with the learned steps
(edgedet.bench.export).
"""
