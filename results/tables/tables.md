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

Channel pruning in steps of 10 % of the original channels. Start model: YOLO26s + KD. GFLOPs at 640 px. After the step: mAP@0.5 right after the channels were removed, with new batch-normalization statistics and before any training. The test split was measured for the reported levels.

| Channels removed | Parameters (M) | GFLOPs | Epochs | Val, after the step | Val, fine-tuned | Test, fine-tuned |
|:---|---:|---:|---:|---:|---:|---:|
| 0 % | 9.95 | 22.75 | - | - | 0.847 | 0.801 |
| 10 % | 8.46 | 19.10 | 6 | 0.598 | 0.826 | - |
| 20 % | 7.10 | 15.15 | 20 | 0.346 | 0.824 | 0.780 |
| 30 % | 5.85 | 12.44 | 6 | 0.464 | 0.797 | - |
| 40 % | 4.79 | 9.38 | 20 | 0.050 | 0.785 | 0.756 |
| 50 % | 3.86 | 7.18 | 6 | 0.175 | 0.765 | - |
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
| SVD 0.90 | YOLO26m | 12 | 0.01 | 1.0 | 2 x Tesla T4 |
| SVD 0.85 | YOLO26m | 12 | 0.01 | 1.0 | 2 x Tesla T4 |
| SVD 0.80 | YOLO26m | 12 | 0.01 | 1.0 | 2 x Tesla T4 |
| LSQ W8A8, lr0 0.01 | YOLO26m | 12 | 0.01 | 1.6 | 2 x Tesla T4 |
| LSQ W8A8 | YOLO26m | 12 | 0.001 | 1.6 | 2 x Tesla T4 |
| LSQ W4A8 | YOLO26m | 12 | 0.01 | 1.7 | 2 x Tesla T4 |
| LSQ W4A4 | YOLO26m | 12 | 0.01 | 1.7 | 2 x Tesla T4 |
| YOLO26n + LSQ W8A8 | YOLO26m | 12 | 0.001 | 1.1 | 2 x Tesla T4 |
| Total |  | 414 |  | 32.9 |  |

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
