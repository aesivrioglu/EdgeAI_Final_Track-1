# Tables

Written by notebook 08 from the files under `results/`. Do not edit by hand.

## accuracy_test

Accuracy on the test split. Each row from + KD to + LSQ W8A8 adds one technique to the row above. 1:1 is the one-to-one head. The class columns give the AP@0.5 with the NMS head.

| Model | mAP@0.5 | mAP@0.5:0.95 | mAP@0.5 (1:1) | mAP@0.5:0.95 (1:1) | Vehicle | Human | UAP | UAI |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26m | 0.816 | 0.662 | 0.815 | 0.656 | 0.831 | 0.457 | 0.988 | 0.989 |
| YOLO26s | 0.798 | 0.640 | 0.791 | 0.632 | 0.802 | 0.413 | 0.987 | 0.989 |
| + KD | 0.801 | 0.648 | 0.799 | 0.644 | 0.811 | 0.415 | 0.989 | 0.989 |
| + pruning 20 % | 0.780 | 0.616 | 0.776 | 0.606 | 0.779 | 0.387 | 0.976 | 0.979 |
| + SVD 0.80 | 0.763 | 0.595 | 0.752 | 0.581 | 0.756 | 0.350 | 0.981 | 0.963 |
| + LSQ W8A8 | 0.768 | 0.596 | 0.762 | 0.581 | 0.766 | 0.354 | 0.980 | 0.971 |
| YOLO26n | 0.757 | 0.603 | 0.747 | 0.589 | 0.747 | 0.320 | 0.980 | 0.979 |
| YOLO26n + LSQ W8A8 | 0.752 | 0.571 | 0.739 | 0.559 | 0.739 | 0.317 | 0.981 | 0.972 |

## accuracy_val

Accuracy on the val split. Each row from + KD to + LSQ W8A8 adds one technique to the row above. 1:1 is the one-to-one head. The class columns give the AP@0.5 with the NMS head.

| Model | mAP@0.5 | mAP@0.5:0.95 | mAP@0.5 (1:1) | mAP@0.5:0.95 (1:1) | Vehicle | Human | UAP | UAI |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26m | 0.870 | 0.706 | 0.865 | 0.698 | 0.861 | 0.635 | 0.989 | 0.997 |
| YOLO26s | 0.843 | 0.680 | 0.835 | 0.671 | 0.832 | 0.569 | 0.985 | 0.988 |
| + KD | 0.847 | 0.680 | 0.845 | 0.678 | 0.840 | 0.577 | 0.981 | 0.989 |
| + pruning 20 % | 0.824 | 0.650 | 0.814 | 0.636 | 0.815 | 0.537 | 0.970 | 0.975 |
| + SVD 0.80 | 0.796 | 0.621 | 0.781 | 0.605 | 0.797 | 0.492 | 0.954 | 0.943 |
| + LSQ W8A8 | 0.798 | 0.620 | 0.790 | 0.605 | 0.801 | 0.489 | 0.928 | 0.972 |
| YOLO26n | 0.781 | 0.618 | 0.758 | 0.596 | 0.779 | 0.462 | 0.961 | 0.924 |
| YOLO26n + LSQ W8A8 | 0.778 | 0.596 | 0.737 | 0.559 | 0.773 | 0.450 | 0.949 | 0.942 |

## sources_test

mAP@0.5 on the two image sources of the test split. The VisDrone part holds vehicles and people, the landing part all four classes.

| Model | VisDrone | VisDrone (1:1) | Landing | Landing (1:1) |
|:---|---:|---:|---:|---:|
| YOLO26m | 0.638 | 0.638 | 0.839 | 0.839 |
| YOLO26s | 0.601 | 0.594 | 0.805 | 0.783 |
| + KD | 0.606 | 0.607 | 0.835 | 0.815 |
| + pruning 20 % | 0.577 | 0.578 | 0.822 | 0.814 |
| + SVD 0.80 | 0.547 | 0.548 | 0.813 | 0.801 |
| + LSQ W8A8 | 0.554 | 0.555 | 0.810 | 0.805 |
| YOLO26n | 0.528 | 0.519 | 0.815 | 0.806 |
| YOLO26n + LSQ W8A8 | 0.523 | 0.520 | 0.798 | 0.794 |

## pruning

Channel pruning in steps of 10 % of the original channels. Start model: YOLO26s + KD. GFLOPs at 640 px. After the step: mAP@0.5 right after the channels were removed, with new batch-normalization statistics and before any training.

| Channels removed | Parameters (M) | GFLOPs | Epochs | Val, after the step | Val, fine-tuned | Test, fine-tuned |
|:---|---:|---:|---:|---:|---:|---:|
| 0 % | 9.95 | 22.75 | - | - | 0.847 | 0.801 |
| 10 % | 8.46 | 19.10 | 6 | 0.598 | 0.826 | 0.794 |
| 20 % | 7.10 | 15.15 | 20 | 0.346 | 0.824 | 0.780 |
| 30 % | 5.85 | 12.44 | 6 | 0.464 | 0.797 | 0.776 |
| 40 % | 4.79 | 9.38 | 20 | 0.050 | 0.785 | 0.756 |
| 50 % | 3.86 | 7.18 | 6 | 0.175 | 0.765 | 0.742 |
| 60 % | 3.06 | 5.35 | 20 | 0.006 | 0.763 | 0.731 |

## factorization

Low-rank factorization at 3 energy thresholds. Start model: Pruning 20 %. GFLOPs at 640 px. After the step: mAP@0.5 right after the factorization, with new batch-normalization statistics and before any training.

| Energy kept | Factorized layers | Parameters (M) | GFLOPs | Val, after the step | Val, fine-tuned | Test, fine-tuned |
|:---|---:|---:|---:|---:|---:|---:|
| none | - | 7.10 | 15.15 | - | 0.824 | 0.780 |
| 0.90 | 11 of 108 | 6.69 | 14.57 | 0.812 | 0.806 | 0.784 |
| 0.85 | 59 of 108 | 5.72 | 12.32 | 0.583 | 0.805 | 0.776 |
| 0.80 | 93 of 108 | 4.73 | 10.73 | 0.239 | 0.796 | 0.763 |

## quantization

LSQ quantization. A quantized model stands below the model it starts from. Bits of the weights and of the activations; the first convolution and the final prediction convolutions keep 8 bits. After the step: mAP@0.5 with the first quantizer steps and before any training.

| Model | Bits W / A | lr0 | Val, after the step | Val | Val (1:1) | Test | Test (1:1) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| SVD 0.80 | 32 / 32 | - | - | 0.796 | 0.781 | 0.763 | 0.752 |
| LSQ W8A8, lr0 0.01 | 8 / 8 | 0.01 | 0.785 | 0.758 | 0.729 | 0.732 | 0.716 |
| LSQ W8A8 | 8 / 8 | 0.001 | 0.785 | 0.798 | 0.790 | 0.768 | 0.762 |
| LSQ W4A8 | 4 / 8 | 0.01 | 0.643 | 0.694 | 0.707 | 0.654 | 0.656 |
| LSQ W4A4 | 4 / 4 | 0.01 | 0.024 | 0.643 | 0.535 | 0.638 | 0.574 |
| YOLO26n | 32 / 32 | - | - | 0.781 | 0.758 | 0.757 | 0.747 |
| YOLO26n + LSQ W8A8 | 8 / 8 | 0.001 | 0.781 | 0.778 | 0.737 | 0.752 | 0.739 |

## teacher

What the teacher adds to the recovery after pruning. The stage Pruning 20 % was fine-tuned twice from the same pruned weights and with the same options: with the distillation loss of the YOLO26m teacher, as in the chain, and without it. mAP@0.5 unless a column says otherwise.

| Fine-tuning | Epochs | Hours | Val | Val (1:1) | Test | Test (1:1) | Test, mAP@0.5:0.95 | Test, mAP@0.5:0.95 (1:1) | Test, VisDrone part |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| with the teacher | 20 | 1.7 | 0.824 | 0.814 | 0.780 | 0.776 | 0.616 | 0.606 | 0.577 |
| without the teacher | 20 | 1.0 | 0.820 | 0.809 | 0.784 | 0.782 | 0.626 | 0.618 | 0.580 |

## training

Training runs: epochs, initial learning rate and training time on the GPUs of the session.

| Run | Teacher | Epochs | lr0 | Hours | GPUs |
|:---|---:|---:|---:|---:|---:|
| YOLO26m | - | 60 | 0.01 | 5.9 | 2 x Tesla T4 |
| YOLO26s | - | 60 | 0.01 | 3.0 | 2 x Tesla T4 |
| YOLO26n | - | 60 | 0.01 | 2.5 | 2 x Tesla T4 |
| YOLO26s + KD | YOLO26m | 60 | 0.01 | 4.9 | 2 x Tesla T4 |
| Pruning 10 % | YOLO26m | 6 | 0.01 | 0.5 | 2 x Tesla T4 |
| Pruning 20 % | YOLO26m | 20 | 0.01 | 1.7 | 2 x Tesla T4 |
| Pruning 30 % | YOLO26m | 6 | 0.01 | 0.5 | 2 x Tesla T4 |
| Pruning 40 % | YOLO26m | 20 | 0.01 | 1.5 | 2 x Tesla T4 |
| Pruning 50 % | YOLO26m | 6 | 0.01 | 0.4 | 2 x Tesla T4 |
| Pruning 60 % | YOLO26m | 20 | 0.01 | 1.4 | 2 x Tesla T4 |
| Pruning 20 %, no teacher | - | 20 | 0.01 | 1.0 | 2 x Tesla T4 |
| SVD 0.90 | YOLO26m | 12 | 0.01 | 1.0 | 2 x Tesla T4 |
| SVD 0.85 | YOLO26m | 12 | 0.01 | 1.0 | 2 x Tesla T4 |
| SVD 0.80 | YOLO26m | 12 | 0.01 | 1.0 | 2 x Tesla T4 |
| LSQ W8A8, lr0 0.01 | YOLO26m | 12 | 0.01 | 1.6 | 2 x Tesla T4 |
| LSQ W8A8 | YOLO26m | 12 | 0.001 | 1.6 | 2 x Tesla T4 |
| LSQ W4A8 | YOLO26m | 12 | 0.01 | 1.7 | 2 x Tesla T4 |
| LSQ W4A4 | YOLO26m | 12 | 0.01 | 1.7 | 2 x Tesla T4 |
| YOLO26n + LSQ W8A8 | YOLO26m | 12 | 0.001 | 1.1 | 2 x Tesla T4 |
| Total |  | 434 |  | 33.9 |  |

## dataset

Images and boxes of the four-class dataset.

| Split | Source | Images | Vehicle | Human | UAP | UAI |
|:---|---:|---:|---:|---:|---:|---:|
| train | visdrone | 6,471 | 236,806 | 89,908 | 0 | 0 |
| train | landing | 1,139 | 1,159 | 2,663 | 607 | 754 |
| val | visdrone | 548 | 24,790 | 10,560 | 0 | 0 |
| val | landing | 444 | 567 | 547 | 244 | 200 |
| test | visdrone | 1,610 | 47,719 | 24,329 | 0 | 0 |
| test | landing | 467 | 19 | 1,538 | 437 | 431 |

## summary

Every model at 960 px and batch 1, measured on Kaggle, Tesla T4, Intel(R) Xeon(R) CPU @ 2.00GHz. Accuracy on the test split through the one-to-one head, the head that is exported and timed. Weights: storage at their bit widths. GFLOPs of the deployed model. TensorRT: median latency, throughput, added GPU memory and energy of the FP16 engine, or of the INT8 engine for an 8-bit model. CPU: median latency in ONNX Runtime with 2 threads. A 4-bit model runs in none of these runtimes.

| Model | mAP@0.5 (1:1) | Weights (MB) | GFLOPs | TensorRT (ms) | Images/s | GPU memory (MiB) | Energy (J/image) | CPU (ms) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26m | 0.815 | 81.41 | 153.9 | 14.08 | 72 | 478 | 0.922 | 881 |
| YOLO26s | 0.791 | 37.87 | 47.4 | 6.75 | 149 | 284 | 0.438 | 298 |
| YOLO26n | 0.747 | 9.56 | 12.4 | 3.46 | 288 | 200 | 0.227 | 101 |
| YOLO26s + KD | 0.799 | 37.87 | 47.4 | 6.71 | 149 | 284 | 0.437 | 300 |
| Pruning 20 % | 0.776 | 27.18 | 31.9 | 6.00 | 167 | 278 | 0.389 | 230 |
| Pruning 40 % | 0.752 | 18.48 | 20.1 | 4.98 | 202 | 240 | 0.322 | 160 |
| Pruning 60 % | 0.722 | 11.86 | 11.7 | 3.74 | 267 | 208 | 0.245 | 105 |
| SVD 0.90 | 0.776 | 25.57 | 30.6 | 6.01 | 167 | 278 | 0.387 | 224 |
| SVD 0.85 | 0.773 | 21.79 | 25.8 | 5.96 | 168 | 278 | 0.388 | 202 |
| SVD 0.80 | 0.752 | 18.04 | 22.6 | 5.84 | 171 | 214 | 0.380 | 192 |
| LSQ W8A8, lr0 0.01 | 0.716 | 4.63 | 22.6 | 5.92 | 170 | 228 | 0.388 | 263 |
| LSQ W8A8 | 0.762 | 4.63 | 22.6 | 5.92 | 170 | 226 | 0.385 | 271 |
| LSQ W4A8 | 0.656 | 2.38 | 22.6 | - | - | - | - | - |
| LSQ W4A4 | 0.574 | 2.38 | 22.6 | - | - | - | - | - |
| YOLO26n + LSQ W8A8 | 0.739 | 2.45 | 12.4 | 3.71 | 269 | 174 | 0.246 | 180 |

## sizes

Size of each model as it is deployed, with the head that the benchmark exports. Weights (MB): storage of the weights at their bit widths.

| Model | Bits W / A | Parameters (M) | GFLOPs, 640 px | GFLOPs, 960 px | Weights (MB) | ONNX file (MB) |
|:---|---:|---:|---:|---:|---:|---:|
| YOLO26m | 32 / 32 | 20.35 | 68.10 | 153.91 | 81.41 | 81.9 |
| YOLO26s | 32 / 32 | 9.47 | 20.77 | 47.42 | 37.87 | 38.4 |
| YOLO26n | 32 / 32 | 2.39 | 5.38 | 12.45 | 9.56 | 10.1 |
| YOLO26s + KD | 32 / 32 | 9.47 | 20.77 | 47.42 | 37.87 | 38.4 |
| Pruning 20 % | 32 / 32 | 6.80 | 13.85 | 31.85 | 27.18 | 27.7 |
| Pruning 40 % | 32 / 32 | 4.62 | 8.62 | 20.08 | 18.48 | 19.0 |
| Pruning 60 % | 32 / 32 | 2.96 | 4.90 | 11.71 | 11.86 | 12.4 |
| SVD 0.90 | 32 / 32 | 6.39 | 13.29 | 30.59 | 25.57 | 26.1 |
| SVD 0.85 | 32 / 32 | 5.45 | 11.17 | 25.83 | 21.79 | 22.3 |
| SVD 0.80 | 32 / 32 | 4.51 | 9.71 | 22.55 | 18.04 | 18.6 |
| LSQ W8A8, lr0 0.01 | 8 / 8 | 4.53 | 9.71 | 22.55 | 4.63 | 19.0 |
| LSQ W8A8 | 8 / 8 | 4.53 | 9.71 | 22.55 | 4.63 | 19.0 |
| LSQ W4A8 | 4/8 / 8 | 4.53 | 9.71 | 22.55 | 2.38 | - |
| LSQ W4A4 | 4/8 / 4/8 | 4.53 | 9.71 | 22.55 | 2.38 | - |
| YOLO26n + LSQ W8A8 | 8 / 8 | 2.40 | 5.38 | 12.45 | 2.45 | 10.3 |

## benchmark

Benchmark at 960 px and batch 1, measured on Kaggle, Tesla T4, Intel(R) Xeon(R) CPU @ 2.00GHz. GPU memory: what the measurement added to the idle GPU. The CPU runtimes use 2 threads.

| Model | Runtime | Median (ms) | p95 (ms) | Images/s | GPU memory (MiB) | Power (W) | Energy (J/image) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26m | PyTorch FP32 | 66.44 | 67.69 | 15.0 | 506 | 67.1 | 4.464 |
| YOLO26m | TensorRT FP16 | 14.08 | 14.57 | 71.5 | 478 | 66.0 | 0.922 |
| YOLO26m | ONNX Runtime FP32 | 881.30 | 940.76 | 1.1 | - | - | - |
| YOLO26s | PyTorch FP32 | 29.98 | 30.70 | 33.3 | 440 | 65.6 | 1.968 |
| YOLO26s | TensorRT FP16 | 6.75 | 6.91 | 148.9 | 284 | 65.2 | 0.438 |
| YOLO26s | ONNX Runtime FP32 | 297.87 | 318.30 | 3.3 | - | - | - |
| YOLO26n | PyTorch FP32 | 11.56 | 11.84 | 86.3 | 264 | 65.7 | 0.761 |
| YOLO26n | TensorRT FP16 | 3.46 | 3.53 | 288.1 | 200 | 65.5 | 0.227 |
| YOLO26n | ONNX Runtime FP32 | 100.84 | 106.41 | 9.8 | - | - | - |
| YOLO26s + KD | PyTorch FP32 | 29.99 | 30.56 | 33.4 | 440 | 65.7 | 1.969 |
| YOLO26s + KD | TensorRT FP16 | 6.71 | 6.87 | 149.2 | 284 | 65.2 | 0.437 |
| YOLO26s + KD | ONNX Runtime FP32 | 300.29 | 331.48 | 3.3 | - | - | - |
| Pruning 20 % | PyTorch FP32 | 25.12 | 25.82 | 39.8 | 390 | 65.4 | 1.646 |
| Pruning 20 % | TensorRT FP16 | 6.00 | 6.11 | 166.9 | 278 | 64.9 | 0.389 |
| Pruning 20 % | ONNX Runtime FP32 | 230.29 | 240.98 | 4.3 | - | - | - |
| Pruning 40 % | PyTorch FP32 | 17.56 | 17.98 | 56.9 | 296 | 65.8 | 1.156 |
| Pruning 40 % | TensorRT FP16 | 4.98 | 5.11 | 201.7 | 240 | 64.9 | 0.322 |
| Pruning 40 % | ONNX Runtime FP32 | 160.03 | 167.88 | 6.2 | - | - | - |
| Pruning 60 % | PyTorch FP32 | 12.13 | 12.45 | 82.0 | 324 | 65.8 | 0.803 |
| Pruning 60 % | TensorRT FP16 | 3.74 | 3.81 | 267.1 | 208 | 65.4 | 0.245 |
| Pruning 60 % | ONNX Runtime FP32 | 104.70 | 110.07 | 9.5 | - | - | - |
| SVD 0.90 | PyTorch FP32 | 24.73 | 25.34 | 40.4 | 390 | 65.6 | 1.625 |
| SVD 0.90 | TensorRT FP16 | 6.01 | 6.05 | 167.2 | 278 | 64.7 | 0.387 |
| SVD 0.90 | ONNX Runtime FP32 | 224.25 | 238.32 | 4.4 | - | - | - |
| SVD 0.85 | PyTorch FP32 | 23.20 | 23.85 | 43.0 | 386 | 65.6 | 1.525 |
| SVD 0.85 | TensorRT FP16 | 5.96 | 6.07 | 168.3 | 278 | 65.3 | 0.388 |
| SVD 0.85 | ONNX Runtime FP32 | 202.49 | 210.92 | 4.9 | - | - | - |
| SVD 0.80 | PyTorch FP32 | 21.32 | 22.23 | 46.7 | 318 | 65.6 | 1.405 |
| SVD 0.80 | TensorRT FP16 | 5.84 | 5.96 | 171.1 | 214 | 65.1 | 0.380 |
| SVD 0.80 | ONNX Runtime FP32 | 191.76 | 199.69 | 5.2 | - | - | - |
| LSQ W8A8, lr0 0.01 | TensorRT INT8 | 5.92 | 6.03 | 169.7 | 228 | 65.8 | 0.388 |
| LSQ W8A8, lr0 0.01 | ONNX Runtime INT8 | 262.55 | 272.93 | 3.8 | - | - | - |
| LSQ W8A8 | TensorRT INT8 | 5.92 | 5.99 | 169.9 | 226 | 65.4 | 0.385 |
| LSQ W8A8 | ONNX Runtime INT8 | 271.17 | 279.97 | 3.7 | - | - | - |
| YOLO26n + LSQ W8A8 | TensorRT INT8 | 3.71 | 3.78 | 269.0 | 174 | 66.1 | 0.246 |
| YOLO26n + LSQ W8A8 | ONNX Runtime INT8 | 179.64 | 192.04 | 5.5 | - | - | - |
