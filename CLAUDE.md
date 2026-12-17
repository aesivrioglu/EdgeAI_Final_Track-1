# CLAUDE.md

Project brief for Claude Code. Written on 7 Dec 2026 from the planning chat, updated on 13 Dec 2026. Update it when a decision changes.

## What this repository is

Final project for ECE 568, Optimization for Edge AI (Abdullah Gül University, instructor Dr. Khaled Hejja). Solo project by Ahmet Eren Sivrioğlu.

The grade comes from a journal-style paper (Elsevier Neurocomputing template, `elsarticle.cls` in its double-column layout, at most 24 pages with the references). This repository and its Colab notebooks are a pass/fail deliverable: the instructor must be able to open the repository and run the notebooks on Google Colab. A 5-minute video walks through them.

Deadline: the guideline says Friday of Week 14, 23:59 TRT. A note of the instructor that the author passed on on 17 Dec 2026 says Friday of Week 15, 23:59 TRT, no extensions. By our count Week 14 ends on 1 Jan 2027 and Week 15 on 8 Jan 2027. The count is ours and not confirmed. Internal target for everything: 25 Dec 2026.

Literature notes, paper framing and the LaTeX text live in the Claude project "Edge AI - Midterm/Final", not in this repository. The paper is written in Overleaf.

## Source documents

Keep these PDFs in `docs/`, which is listed in `.gitignore`. The course guideline is the instructor's material, and the competition documents are linked below.

- `docs/ECE568_final_guidelines.pdf`: the course's final project instructions. Sections 1 to 3 hold the deliverables, the grading rubric and the required paper sections.
- `docs/2026_HYZ_teknik_sartname.pdf`: TEKNOFEST 2026 technical specification, in Turkish. Source: https://cdn.teknofest.org/media/upload/userFormUpload/2026_HAVACILIKTA_YAPAY_ZEKA_TEKNIK_SARTNAME_TR_v1_2026_04_20_QotGO.pdf
- `docs/2026_HYZ_genel_sartname.pdf`: the general rules, lower priority. Source: https://cdn.teknofest.org/media/upload/userFormUpload/2026_HAVACILIKTA_YAPAY_ZEKA_TR__1nPH7.pdf

The class definitions, the motion-state and landing-suitability rules, the output format and the Mission 1 scoring come from the technical specification. Read its Mission 1 section before writing the class mapping or `post/`. Do not take these rules from memory or from other teams' reports.

## Task

TEKNOFEST 2026, Artificial Intelligence in Aviation, Mission 1 only.

- Detect four classes in aerial frames: Vehicle (0), Human (1), UAP, the flying car park (2), UAI, the flying ambulance landing area (3).
- Report vehicle motion state (0 stationary, 1 moving) and landing-area suitability (0 unsuitable, 1 suitable).
- Metric: mAP at IoU >= 0.5.
- Speed: the specification asks for hardware that can process one frame per second, names no device and does not score speed (section 7, p. 23). The laptop or Raspberry Pi 5 (8 GB) comes from the course guideline (Track 1, item 6). In the paper, cite each source only for what it says.

We are not entering the competition. The mission defines the problem and the constraints for the paper.

## Research question

How much detection accuracy survives when a YOLO26 detector goes through four compression steps to fit a Pi-5-class CPU budget, and is the compressed larger model better than a smaller model trained directly?

Reference point from the Ultralytics Raspberry Pi 5 benchmark (ONNX, FP32, 640 px, inference only): YOLO26n 128 ms, YOLO26s 353 ms, YOLO26m 994 ms per image. Aerial frames need more than 640 px for people, and compute grows with the pixel count, so the 1 FPS floor is a real limit for anything larger than the nano model.

## Decisions fixed on 7 Dec 2026

| Topic | Decision |
|---|---|
| Model family | Ultralytics YOLO26 |
| Models | teacher YOLO26m, student YOLO26s, YOLO26n trained as the small-model reference |
| Four techniques | knowledge distillation, structured channel pruning, SVD low-rank factorization, LSQ quantization-aware training |
| Order | KD, pruning, SVD, LSQ QAT. The KD loss is reused as the recovery loss in every fine-tuning stage |
| Bit widths | W8A8 measured on real runtimes. W4A8 and W4A4 reported for accuracy and model size only, first and last layers kept at 8 bits |
| Mamba | optional side experiment, only after the four techniques and the benchmark tables are finished |
| State outputs | light post-processing on top of the detector, outside the compression study |
| Platforms | every number in the paper's benchmark tables comes from Google Colab with a T4. Kaggle (two T4s, about 30 GPU hours a week) is for long training runs |
| Paper claim | a four-technique chain on one multi-class aerial detector, with the per-class cost of each step. No claim of being the first sub-8-bit aerial detector measured on a device |

Fixed on 14 Dec 2026, after the three baselines were trained on Kaggle:

- Input resolution 960, 60 epochs for a full training (`configs/train.yaml`). The validation curves of all three baselines are flat after epoch 30 to 40, so the fine-tuning stages can be shorter.
- Model pair: teacher YOLO26m, student YOLO26s.
- Class mapping (`configs/dataset.yaml`): checked against the Mission 1 section of the technical specification. One point is our reading: a bicycle without a rider is labelled Vehicle. The specification lists motor vehicles and says only that a bicycle and its rider are one Vehicle.

Fixed on 15 Dec 2026, for the pruning stage (`configs/prune.yaml`, `edgedet.prune.steps`):

- Pruning in steps of 10 % of the original channels, from `yolo26s_kd` to 60 %. The levels 20, 40 and 60 % are the ablation. A level counts from the original model, so its layer sizes equal those of one-shot pruning at that ratio.
- Importance: weight L2. Channel counts stay multiples of 8 (`round_to: 8`), as in the original model. Torch-Pruning rounds the kept channels down, so a layer of 16 channels would drop to 8 at the 10 % level. `NearestMultiplePruner` keeps the nearest multiple and at least 8.
- Why multiples of 8: speed probe on one T4 (PyTorch 2.11, YOLO26s with COCO weights, random 960 px images). Half-precision forward pass at batch 8, counts as pruned against rounded: 114.8 and 96.6 ms at 10 %, 99.2 and 92.1 ms at 20 %, 82.9 and 74.8 ms at 40 %, 52.3 and 50.3 ms at 60 %. The unpruned model needs 92.3 ms. A training step with mixed precision: 356 and 313 ms at 10 %, 271 and 246 ms at 40 %, unpruned 291 ms. The parameter counts differ by less than 1 %. A first chain without rounding was stopped after 3 epochs for this reason. In FP32 at batch 1 the latency follows the FLOPs (33.1 ms unpruned, 19.4 ms at 40 %). In half precision at batch 1 it stays near 19 to 21 ms for every model, so the PyTorch number says little there and the TensorRT measurement has to decide. These numbers are from a scratch script. They guide the design and do not enter the paper.
- Fine-tuning: 6 epochs after a step between two reported levels, 20 epochs for a reported level, 78 epochs in total. Same optimizer, `lr0`, batch and image size as the baselines, 1 warm-up epoch, distillation loss with the YOLO26m teacher. On two T4s the distillation run used 6.7 GB of 15 GB per GPU at batch 16, so memory does not limit the batch. It stays at 16 to keep the runs comparable.
- Test split: nothing is chosen from it. Epochs, step size and `best.pt` are chosen on the validation split. Notebooks 02 to 04 write test accuracy next to the validation accuracy. The paper's tables take both from notebook 07 on Colab.

Fixed on 15 Dec 2026, after the pruning chain had finished (`results/prune/`, `results/train/yolo26s_p*.json`):

- The chain ran in one Kaggle session at commit `0b273b2`: six steps, 78 epochs, 6.0 training hours.
- Validation mAP@0.5 with the NMS head: 0.847 before pruning, 0.824 at 20 %, 0.785 at 40 %, 0.763 at 60 %. The directly trained YOLO26n has 0.781. YOLO26n with four classes has 2.54 M parameters and 6.04 GFLOPs at 640 px (same counter; corrected on 17 Dec 2026 from 2.51 M and 5.90, see the results of the benchmark below). At 40 % the pruned YOLO26s has the accuracy of YOLO26n with 1.6 times its GFLOPs (9.38), and at 60 % it has fewer GFLOPs (5.35) and 0.018 less mAP@0.5. By FLOPs the small model trained directly is ahead. The latency measurements decide what the paper says about the second half of the research question.
- The SVD stage starts from `yolo26s_p20`: the largest reported level within 0.03 mAP@0.5 of the unpruned student. From 40 % the later steps would start at the accuracy of YOLO26n.
- The SVD thresholds stay 0.90, 0.85 and 0.80. On `yolo26s_p20` they factorize 11, 59 and 93 of 108 layers and keep 96, 81 and 71 % of the GFLOPs (CPU check of the sizes, 640 px).
- Fine-tuning of an SVD variant: 12 epochs. In the 20-epoch pruning stages the validation mAP@0.5 after epoch 12 was 0.000 to 0.014 below the value after epoch 20. The LSQ stage is planned with the same length.
- Epoch times on two T4s at 960 px: YOLO26s 3.0 minutes without a teacher and 4.9 with the teacher, the pruned models 4.1 to 5.0 minutes with the teacher. The teacher costs about 40 % of an epoch. It stays, because every stage uses the same recovery loss.
- The resolution stays 960 px for every stage. A lower resolution in the later stages would mix its effect with the effect of the technique.

Results of the SVD run, read on 16 Dec 2026 (`results/svd/`, `results/train/yolo26s_p20_svd*.json`, Kaggle session at commit `825000a`):

- Validation mAP@0.5 and mAP@0.5:0.95 with the NMS head, GFLOPs at 640 px: start `yolo26s_p20` 0.824, 0.650 and 15.15. Threshold 0.90: 0.806, 0.636 and 14.57. Threshold 0.85: 0.805, 0.635 and 12.32. Threshold 0.80: 0.796, 0.621 and 10.73.
- The 0.90 variant changes almost nothing and still ends 0.018 below its start on the validation split. On the test split it is 0.004 above. The start weights were the best of 20 epochs, picked at a peak of a curve that moves by about 0.01 from epoch to epoch. Differences of this size between runs are noise of that choice, and the paper should compare the variants with each other and not only with the start.
- Against the 0.90 variant the 0.85 variant costs 0.001 mAP@0.5 on the validation split for 15 % fewer GFLOPs, and the 0.80 variant costs 0.010 for 26 % fewer.
- At equal GFLOPs the factorized models are level with or ahead of further pruning: 0.85 has 0.805 at 12.32 GFLOPs against 0.797 for 30 % pruning at 12.44 (which had only 6 epochs), and 0.80 has 0.796 at 10.73 against 0.785 for 40 % pruning at 9.38. Whether this holds for latency has to come from notebook 07, because a factorized model has more layers. Read on 17 Dec 2026: it does not hold, see the results of the benchmark below.
- Fixed on 16 Dec 2026: the LSQ stage starts from `yolo26s_p20_svd80` (`configs/quant.yaml`, `configs/bench.yaml`). The author's rule was to take the 0.80 variant if it is faster and its accuracy is close. On the validation split it is 0.008 mAP@0.5 below the 0.85 variant, with 13 % fewer GFLOPs.
- Speed check behind this choice: laptop CPU, ONNX Runtime 1.32, FP32, 960 px, batch 1, one-to-one head, median of at least 30 calls, two rounds. With 4 threads: `yolo26s_p20` 158 and 165 ms, 0.90 variant 164 and 150 ms, 0.85 variant 144 and 140 ms, 0.80 variant 133 and 133 ms. With 2 threads: 260 and 225 ms, 213 and 219 ms, 193 and 193 ms, 171 and 173 ms. So in ONNX Runtime the factorized models are faster than their start, unlike in PyTorch on the same CPU (see the SVD notes below). The 0.80 variant is 5 to 8 % faster than the 0.85 variant with 4 threads and about 11 % with 2. These numbers are from a scratch script on a laptop that ran other programs. They guide the choice and do not enter the paper.
- The LSQ code takes the factorized model (CPU check on the weights of the 0.80 variant with random images): 227 convolutions, all quantized, both halves of the 93 factorized layers included. Every step gets a gradient. The W8A8 model exports with Q/DQ nodes, and all 191 convolutions of the one-to-one graph read a dequantized input and weight. `tests/test_quant.py` now quantizes a factorized model.
- To watch in the LSQ results: the tensor between the two halves of a factorized layer has no activation function before it, and 93 such tensors are quantized. With 4-bit activations each of them has 15 levels.

Results of the LSQ run, read on 16 Dec 2026 (`results/quant/`, `results/train/yolo26s_p20_svd80_w*a*.json`). The project account had used its weekly GPU quota, so at the author's request the run was made on the author's second Kaggle account (`werthercbc`), in two sessions at the same time at commit `c64f579`: W8A8 in one, W4A8 and W4A4 in the other. The weights came from a private dataset of that account, copied unchanged from the outputs of notebooks 04 and 05. The quant files of the two sessions hold different variant names and were merged by name.

- Validation mAP@0.5 and mAP@0.5:0.95 with the NMS head. Start `yolo26s_p20_svd80`: 0.796 and 0.621. W8A8: 0.785 and 0.606 with the first steps and no training, 0.758 and 0.539 after 12 epochs. W4A8: 0.643 and 0.423, then 0.694 and 0.491. W4A4: 0.024 and 0.009, then 0.643 and 0.413. Test mAP@0.5 after training: 0.732, 0.654 and 0.638 (start 0.763). One-to-one head on the validation split: 0.729, 0.707 and 0.535 (start 0.781).
- The fine-tuning made W8A8 worse than the same model before any training (0.758 against 0.785; both measured by `edgedet.bench.accuracy.evaluate`). After all four steps the model is below the directly trained YOLO26n (0.781 on val, 0.757 on test). This holds for the first run only, see the two further W8A8 runs below.
- The curves point at the training recipe and not at the quantizer. In all three runs the training box and classification losses rose during the mosaic epochs (W8A8 box loss 1.86 after epoch 1 and 2.31 after epoch 9) while the distillation loss fell. In the unquantized SVD runs with the same recipe these losses fell or stayed flat. W8A8 was best in its last epoch, at the smallest learning rate, and still rising. W4A8 was best at epoch 3 and fell to 0.615 at epoch 5.
- The recipe is the one of every stage: MuSGD, `lr0` 0.01, 1 warm-up epoch. In MuSGD Ultralytics gives the class branches of the head (`cv3`, `one2one_cv3`) three times the learning rate, so the quantizer steps in these branches train at 0.03.
- Per class (val AP@0.5, NMS head), from `yolo26s_kd` to W8A8: vehicle 0.840 to 0.746, human 0.577 to 0.432, UAP 0.981 to 0.896, UAI 0.989 to 0.957. Human loses the most at every step.
- Fixed on 16 Dec 2026 by the author: W8A8 is trained once more with `lr0` 0.001, ten times smaller, and everything else as before (`yolo26s_p20_svd80_w8a8_lowlr`, a `tag` in `configs/quant.yaml`). The first W8A8 run stays in the results as the run with the shared recipe. The paper has to say that the 8-bit model got its own learning rate, and why. A warm-up effect was ruled out: `configs/train.yaml` sets `warmup_bias_lr` to 0, and the quantizer steps sit in weight groups, so every learning rate starts the warm-up at 0.
- W4A4 is not trained again for now (left to Claude by the author, 16 Dec). Its validation mAP@0.5 during training was flat over the last four epochs (0.653, 0.639, 0.644, 0.657), so a longer run with the same settings promises little for about 3.4 GPU hours, and no runtime that we measure executes 4-bit codes. If the smaller learning rate helps W8A8, the useful next 4-bit run changes the settings, not only the length.
- Fixed on 16 Dec 2026 by the author: the directly trained YOLO26n is quantized to W8A8 as well, by the same code and with the settings of the run with the smaller learning rate, teacher included (`yolo26n_w8a8_lowlr`, a pair with its own `start` in `configs/quant.yaml`). The last model of the chain has 8 bits, so the small model is compared at 8 bits too. Notebook 07 measures it in the same Colab session as every other model.

Results of the two further W8A8 runs, read on 16 Dec 2026 (`results/quant/`, `results/train/yolo26s_p20_svd80_w8a8_lowlr.json`, `results/train/yolo26n_w8a8_lowlr.json`). Both ran on `werthercbc`, each in a session of its own: the chain model at commit `917823c` (12 epochs, 1.6 hours), YOLO26n at commit `d29ce50` (12 epochs, 1.1 hours). The quant files now join four sessions by variant name.

- `yolo26s_p20_svd80_w8a8_lowlr`, mAP@0.5 and mAP@0.5:0.95. Validation: 0.798 and 0.620 with the NMS head, 0.790 and 0.605 one-to-one. Test: 0.768 and 0.596 with the NMS head, 0.762 and 0.581 one-to-one. Its unquantized start `yolo26s_p20_svd80` has 0.796 and 0.621, 0.781 and 0.605, 0.763 and 0.595, 0.752 and 0.581. With `lr0` 0.001 the 8-bit model is level with its start on both splits and both heads (mAP@0.5 between 0.001 and 0.010 above it, inside the noise). The first run with `lr0` 0.01 had 0.758, 0.729, 0.732 and 0.716 mAP@0.5 in the same order.
- Its curve: the training box loss is 1.81 after epoch 1, 1.79 after epoch 9 and 1.69 at the end, and the validation mAP@0.5 during training stays between 0.791 and 0.802 in all 12 epochs. The rise of the losses in the first run (box loss 1.85 to 2.30) is gone. This supports the reading that the learning rate of the other stages was too large for a model with quantizers. It does not show that 8 bits cost accuracy on this model.
- The W8A8 row of the paper is this run. The paper has to give its learning rate, and it can show the first run as the result of the shared recipe.
- `yolo26n_w8a8_lowlr`. Validation: 0.778 and 0.596 with the NMS head, 0.737 and 0.559 one-to-one. Test: 0.752 and 0.571 with the NMS head, 0.739 and 0.559 one-to-one. The unquantized YOLO26n has 0.781 and 0.618, 0.758 and 0.596, 0.757 and 0.603, 0.747 and 0.589. So YOLO26n loses 0.003 to 0.021 mAP@0.5 and 0.022 to 0.037 mAP@0.5:0.95 at 8 bits.
- Where YOLO26n loses: in the landing part, not in the VisDrone part. VisDrone mAP@0.5 moves by -0.009 to +0.001 over the two splits and heads, VisDrone mAP@0.5:0.95 by -0.006 to -0.012. Landing mAP@0.5:0.95 falls by 0.034 to 0.051. On the validation split the one-to-one UAP value falls from 0.930 to 0.848. The landing part rests on few boxes (see the reading below), so the size of this loss is uncertain.
- Unlike the chain model, YOLO26n did not gain from the training with quantizers. On the validation split with the NMS head it had 0.781 and 0.604 with the first steps and no training, and 0.778 and 0.596 after 12 epochs. The chain model went from 0.785 and 0.606 to 0.798 and 0.620. One known difference between the two runs besides the model: the chain model was trained with the teacher in every earlier stage, YOLO26n never. Its distillation loss is 7.47 after epoch 1 and 2.20 at the end (chain model 6.91 and 1.51), and its validation mAP@0.5 during training is 0.763 after epoch 1 and 0.777 at the end. Whether the teacher holds YOLO26n back cannot be read from these runs. A YOLO26n W8A8 run without the teacher would show it. Not run.
- Chain against small model at 8 bits, on the test split. NMS head: 0.768 against 0.752 mAP@0.5 and 0.596 against 0.571 mAP@0.5:0.95. One-to-one head: 0.762 against 0.739 and 0.581 against 0.559. Unquantized it was 0.763 against 0.757 and 0.595 against 0.603 (NMS), 0.752 against 0.747 and 0.581 against 0.589 (one-to-one). The lead of the chain model in mAP@0.5 grew from 0.006 to 0.016 with the NMS head and from 0.004 to 0.023 one-to-one. This growth is a gain of the chain model (0.005 and 0.010) plus a loss of YOLO26n (0.005 and 0.008), each inside the noise. In mAP@0.5:0.95 YOLO26n was 0.007 to 0.008 ahead unquantized and is 0.022 to 0.025 behind at 8 bits. This change is the loss of YOLO26n, which lies in the landing part.
- The steadier number is the VisDrone part of the test split, where the chain model was ahead before quantization too: 0.547 against 0.528 unquantized and 0.554 against 0.523 at 8 bits with the NMS head, 0.548 against 0.519 and 0.555 against 0.520 one-to-one. Per class on the whole test split at 8 bits (NMS head): vehicle 0.766 against 0.739, human 0.354 against 0.317, UAP 0.980 against 0.981, UAI 0.971 against 0.972.
- What this comparison costs: the chain model has 4.75 M parameters against 2.55 M (counted with the quantizer steps) and, as unquantized models, 10.73 against 6.04 GFLOPs at 640 px. It saw 110 epochs against 72 (60 and 12) for the 8-bit YOLO26n. One seed each.

Reading of the results so far, written on 16 Dec 2026 for the paper. The values are test mAP@0.5 with the NMS head unless a line says otherwise (`results/*/kaggle_test.json`). The benchmark of notebook 07 was still missing when this was written. Its results are in the block that follows this one.

- All four techniques have run: distillation, pruning in six steps, three factorized variants and the quantized variants. Lines marked "updated" were changed on 16 Dec 2026 after the two further W8A8 runs.
- Take the test split as the main number of the paper. `best.pt` is picked at a peak of the validation curve, so the validation values are optimistic. Validation minus test is 0.054 for YOLO26m, 0.046 for YOLO26s and 0.025 for YOLO26n, and the models lie closer together on the test split.
- The mean over four classes gives half of its weight to UAP and UAI. Both stay between 0.95 and 0.99 for every unquantized model, and they rest on few boxes: 244 and 200 on val, 437 and 431 on test, from 4 and 6 videos. The landing part of the test split has 19 vehicle boxes. The cost of a step shows in the VisDrone part and in the values per class. Differences between neighbouring models in the landing part are noise: on test YOLO26n has 0.815 there and YOLO26s 0.805.
- The exported and timed head is the one-to-one head. Its distance to the NMS head grows with the compression: 0.001 for YOLO26m, 0.011 for the 0.80 SVD variant, 0.015 for the first W8A8 run and 0.064 for W4A4. A latency belongs next to the one-to-one accuracy. Updated: the W8A8 run with the smaller learning rate has 0.006, the 8-bit YOLO26n 0.013 (unquantized 0.010).
- Distillation alone gives +0.003 (0.798 to 0.801). The teacher is only 0.018 above the student. No model was fine-tuned without the teacher, so the paper cannot say that the teacher helps the recovery. This is a limit to name, or a control run to make.
- Human pays at pruning and at factorization: AP@0.5 0.415 after distillation, 0.387 at 20 % pruning, 0.350 for the 0.80 SVD variant. Updated: 8 bits cost it nothing with the smaller learning rate (0.354). The first W8A8 run had 0.289.
- Second half of the research question, by accuracy and GFLOPs at 640 px: the directly trained YOLO26n is ahead. It has 0.757 at 6.04 GFLOPs. The 0.80 SVD variant has 0.763 at 10.73, 40 % pruning 0.756 at 9.38 and 60 % pruning 0.731 at 5.35. The compressed models are points between YOLO26n and YOLO26s. Only the latencies of notebook 07 can still change this order. Updated: at 8 bits the last model of the chain has 0.768 and the 8-bit YOLO26n 0.752, with the same GFLOPs ratio of 1.8. The chain model is more accurate and larger, YOLO26n is smaller and close. Neither is ahead in both.
- The training budgets differ. The last model of the chain saw 60 epochs of distillation, 26 of pruning (10 and 20 %), 12 after the factorization and 12 with quantizers, 110 in total. YOLO26n saw 60. Updated: the 8-bit YOLO26n saw 72.
- Each setting ran with one seed, and a validation curve moves by about 0.01 from epoch to epoch. A difference below 0.01 to 0.015 is not a finding.
- In the rehearsal the INT8 engine was about as fast as the FP16 engine on a T4, and ONNX Runtime ran the Q/DQ file slower than the float file on a CPU. If notebook 07 confirms this, the gain of 8 bits in this study is the file size. Confirmed on 17 Dec 2026.

Results of the benchmark, read on 17 Dec 2026 (`results/bench/kaggle.json`, `kaggle_val.json`, `kaggle_test.json`). One Kaggle session on `werthercbc` (`edgeai-07-benchmark`, commit `e78cde6`, about 2.5 hours, no error in the log). The numbers below are in the tables `sizes` and `benchmark` of `results/tables/tables.md`. Latencies are medians at 960 px and batch 1 through the one-to-one head, and the accuracies next to them are test mAP@0.5 through the same head.

- Machine and settings: one of two T4s, a Xeon at 2.0 GHz with four logical cores, torch 2.11.0, TensorRT 11.5.0.63, ONNX Runtime 1.32.0 with two threads. On the GPU 50 warm-up calls and at least 200 timed calls, on the CPU 3 and at least 30.
- Accuracy: all 18 models were validated again on both splits, and every value is equal to the one its stage wrote. New are the test values of the pruning steps at 10, 30 and 50 %: 0.794, 0.776 and 0.742 with the NMS head. The pruning ablation now has all six steps on the test split, and `accuracy_vs_gflops` uses the test split.
- TensorRT (FP16, INT8 for the 8-bit models), ms: YOLO26m 14.08, YOLO26s 6.75, with distillation 6.71, pruning 20, 40 and 60 % 6.00, 4.98 and 3.74, SVD 0.90, 0.85 and 0.80 6.01, 5.96 and 5.84, the last model of the chain 5.92 (the first W8A8 run the same), YOLO26n 3.46, the 8-bit YOLO26n 3.71.
- ONNX Runtime on the CPU, ms, in the same order: 881, 298, 300, then 230, 160 and 105, then 224, 202 and 192, the last model of the chain 271 (the first W8A8 run 263), YOLO26n 101, the 8-bit YOLO26n 180.
- PyTorch FP32 on the GPU, ms: 66.4, 30.0, 30.0, then 25.1, 17.6 and 12.1, then 24.7, 23.2 and 21.3, YOLO26n 11.6.
- What each step gives. Pruning 20 % removes 33 % of the deployed GFLOPs and 11 % of the TensorRT time, 23 % of the CPU time and 16 % of the PyTorch time. SVD 0.80 removes a further 30 % of the GFLOPs and 3 % of the TensorRT time, 17 % of the CPU time and 15 % of the PyTorch time. The thresholds 0.90 and 0.85 change the TensorRT time by less than 1 % and the CPU time by 3 and 12 %. Distillation changes no size and no time.
- 8 bits make nothing faster in the runtimes we measure. Against the FP16 engine of the same model the INT8 engine is 1.5 % slower for the chain model and 7 % slower for YOLO26n. In ONNX Runtime the Q/DQ file is 41 % slower than the float file of the same model, and 78 % slower for YOLO26n. This is what the rehearsal and the laptop check showed. The gain of 8 bits in this study is storage.
- The whole chain, from YOLO26s to its last model: 0.791 to 0.762, with 53 % fewer deployed GFLOPs (20.77 to 9.71 at 640 px), 12 % less TensorRT time (6.75 to 5.92 ms) and 9 % less CPU time (298 to 271 ms). The unquantized model before the last step has 36 % less CPU time (192 ms) and 0.752.
- Storage of the weights at their bit widths, MB: YOLO26s 37.87, pruning 20 % 27.18, SVD 0.80 18.04, W8A8 4.63, W4A8 and W4A4 2.38. That is 8.2 and 15.9 times smaller than YOLO26s. YOLO26n goes from 9.56 to 2.45. The ONNX file of an 8-bit model is not smaller than the float file (19.0 against 18.6 MB), because a Q/DQ graph stores float weights. The paper has to say that the storage is computed from the bit widths and is not a file that we wrote.
- SVD is the weakest step, as feared on 15 Dec. Pruning 40 % has the accuracy of pruning 20 % with SVD 0.80 (0.752 both, with the NMS head 0.756 against 0.763) and is 15 % faster in TensorRT (4.98 against 5.84 ms) and 17 % faster on the CPU (160 against 192 ms). On the test split the factorized models also lie on the pruning curve at equal GFLOPs and not above it, as they did on the validation split: 0.85 has 0.776 at 12.32 GFLOPs, pruning 30 % has 0.776 at 12.44. The paper should say that the factorization gives a little more than half of its GFLOPs saving as CPU time, almost nothing in TensorRT, and that one more pruning step reaches the same accuracy faster.
- Second half of the research question, now with latencies. YOLO26n has 0.747 at 3.46 ms in TensorRT and 101 ms on the CPU. The last model of the chain has 0.762 at 5.92 ms and 271 ms: 0.015 more for 1.7 times the TensorRT time and 2.7 times the CPU time. Its unquantized start has 0.752 at 5.84 and 192 ms. The compressed YOLO26s at the latency of YOLO26n is pruning 60 %, with 3.74 and 105 ms and 0.722, which is 0.025 below YOLO26n. Pruning 40 % has 0.752 at 4.98 and 160 ms. No compressed model is as fast as YOLO26n at equal or better accuracy. The answer of this study is no: at equal latency the small model trained directly is better, and the chain gives points between YOLO26n and YOLO26s.
- What the chain model keeps for its extra time: 0.015 mAP@0.5 over all test images, which is at the noise level of one seed, and 0.036 in the VisDrone part (0.555 against 0.519, with the NMS head 0.554 against 0.528).
- Energy: the T4 draws 65 to 67 W in every GPU measurement, so the energy per image follows the latency. TensorRT: YOLO26s 0.438 J, the last model of the chain 0.385 J, YOLO26n 0.227 J, the 8-bit YOLO26n 0.246 J. GPU memory added by the TensorRT process: 284, 226, 200 and 174 MiB.
- The 1 FPS floor: on this CPU with two threads every model stays below one second per image at 960 px, YOLO26m too (881 ms, p95 941 ms). The CPU is a Xeon and stands for an edge CPU only as a proxy. The paper must not read these numbers as Raspberry Pi 5 numbers.
- The size of YOLO26n. The trained YOLO26n has 2.54 M parameters and 6.04 GFLOPs at 640 px as trained, and 2.39 M and 5.38 as deployed. The 2.51 M and 5.90 of 15 Dec were counted on a model built from the YAML with four classes. Ultralytics 8.4.236 does not train that model: when it loads the pretrained weights, `BaseModel.load` rebuilds the class branches of the head (`cv3`, `one2one_cv3`) at the width of the pretrained model, so that their hidden layers are taken over. For YOLO26n from the COCO weights that is 80 channels in place of 64. YOLO26s and YOLO26m have 128 and 256 channels there in both cases. The paper takes the sizes from the `sizes` table.
- These are Kaggle numbers. Since 17 Dec 2026 the tables and figures use the Colab benchmark, see the block that follows. The ratios between the models are the same on both machines, the CPU times are not.
- Not measured: a runtime that executes 8-bit convolutions on a CPU (for example OpenVINO), and the INT8 comparison of post-training quantization, the built-in QAT and LSQ.

Results of the Colab benchmark, read on 17 Dec 2026 (`results/bench/colab.json`). With this file the decision of 7 Dec 2026 holds for the sizes, the latencies, the GPU memory and the energy: the tables and figures take them from a Colab T4 (`bench_platforms: [colab, kaggle]`).

- How it ran. The author asked Claude to run it and signed in to Google in the browser pane of the desktop app himself. Notebook 07 was opened from GitHub, with the T4 runtime and "Run all", at commit `3f92d35`. It was the first run of a notebook of this project on Colab: the setup cell, the download of all 18 weights from the release and the TensorRT measurements worked without a change. The benchmark cell took about an hour. The author added the secret `ROBOFLOW_API_KEY` during the run.
- The file was copied by hand out of the file viewer of Colab, because the browser pane cannot save a file and blocks requests from the page to the laptop. The copy has the SHA-256 of the file in the session, computed in the page and on the laptop. The tab was reloaded once during the run. The runtime, its files and the queue of cells were still there after reconnecting.
- Machine: one T4, a Xeon at 2.0 GHz with two logical cores, 12.7 GB RAM, Python 3.13, torch 2.14.1, TensorRT 11.5.0.63, ONNX Runtime 1.32.0 with two threads. The sizes of all 15 models are equal to those of the Kaggle file.
- TensorRT, ms: YOLO26m 12.97, YOLO26s 6.31, with distillation 6.51, pruning 20, 40 and 60 % 5.92, 4.97 and 3.73, SVD 0.90, 0.85 and 0.80 5.85, 5.80 and 5.79, the last model of the chain 5.87 (the first W8A8 run 6.03), YOLO26n 3.52, the 8-bit YOLO26n 3.79. These are within 8 % of the Kaggle values, most within 3 %.
- ONNX Runtime on the CPU, ms: 1679, 600, 573, then 438, 282 and 179, then 424, 376 and 329, the last model of the chain 435 (the first W8A8 run 422), YOLO26n 180, the 8-bit YOLO26n 298. That is 1.6 to 2.0 times the Kaggle values: two threads on two logical cores against two threads on four.
- PyTorch FP32 on the GPU, ms: 48.5, 19.8, 21.3, then 18.4, 13.8 and 9.9, then 18.1, 17.0 and 16.7, YOLO26n 11.3. Up to a third faster than on Kaggle, which had torch 2.11.0.
- The CPU times of Colab are noisy. The 95th percentile is 1.6 to 2.2 times the median for every model, and a median rests on 30 to 97 calls. The paper should give the p95 beside the median for the CPU and read CPU differences of a few percent as noise.
- What each step gives on Colab. Pruning 20 %: 9 % of the TensorRT time and 24 % of the CPU time against the distilled model. SVD 0.80: a further 2 % and 25 %. 8 bits: 1.3 % slower in TensorRT and 32 % slower on the CPU (YOLO26n 8 % and 66 %). The whole chain from YOLO26s: 7 % less TensorRT time (6.31 to 5.87 ms) and 27 % less CPU time (600 to 435 ms), and 45 % less CPU time before the quantization (329 ms).
- The readings of the Kaggle benchmark hold on Colab. 8 bits make nothing faster. Pruning 40 % has the accuracy of pruning 20 % with SVD 0.80 and is 14 % faster in both runtimes. YOLO26n is 1.67 times faster than the last model of the chain in TensorRT and 2.4 times on the CPU. Pruning 60 % has the latency of YOLO26n (6 % more in TensorRT, the same on the CPU) and 0.025 less accuracy.
- One thing differs. The factorization pays more on the Colab CPU: 25 % of the CPU time for 30 % of the GFLOPs, against 17 % on Kaggle. Its place among the steps does not change.
- The Pareto fronts (`accuracy_vs_latency`), computed from the file. TensorRT: YOLO26n, pruning 40 %, SVD 0.85, SVD 0.90, YOLO26s, the distilled YOLO26s, YOLO26m. CPU: pruning 60 %, YOLO26n half a millisecond later, pruning 40 %, SVD 0.85, SVD 0.90, the distilled YOLO26s, YOLO26m. The last model of the chain is on neither front on Colab. On Kaggle it was on the TensorRT front by 0.04 ms. The TensorRT times of the three SVD variants, of pruning 20 % and of the 8-bit model lie within 2 %, so their order on that axis is not a finding.
- The 1 FPS floor on this CPU, at 960 px with two threads: YOLO26m needs 1.68 s for an image and does not reach it. YOLO26s reaches it in the median (0.60 s) and misses it at the 95th percentile (1.08 s). The last model of the chain needs 0.44 s (p95 0.80 s) and YOLO26n 0.18 s. This is the first measurement in this project in which a model fails the floor, and it supports the reason for compressing at all. It is a Colab CPU, not a Raspberry Pi 5.
- Energy in TensorRT: YOLO26s 0.418 J, the last model of the chain 0.392 J, YOLO26n 0.234 J, the 8-bit YOLO26n 0.254 J for an image, at 65 to 68 W. GPU memory added: 282, 210, 198 and 160 MiB.
- The accuracy part of the same session was still running when this was written. Until `colab_val.json` and `colab_test.json` are in the repository, the accuracy in the tables comes from the Kaggle files. The report reads the accuracy files of every benchmark platform, the preferred one last (`edgedet.report.results.load`).

Checked against the guideline on 17 Dec 2026 (`docs/ECE568_final_guidelines.pdf`, sections 1 to 3, read again in full, and the note of the instructor of the same day).

- Weights of the rubric: methodology 40 %, results with the benchmark tables and the trade-off curves 30 %, related work 10 %, and 5 % each for the front matter, the introduction, the conclusions and the references with the declarations. Repository with notebooks and the presentation are pass or fail.
- Met by the repository: four techniques from the course, all trained and measured. Three ablations (pruning ratio, SVD energy, bit width) and the learning-rate pair. Tables with latency, throughput, GPU memory, energy, FLOPs and mAP. A public repository under AGPL-3.0 with ten notebooks that carry Colab links, pinned requirements, `DATA.md`, 121 CPU tests.
- Closed on 17 Dec 2026 for the latencies: the guideline calls the benchmark tables on a Colab T4 mandatory (section 2.2, item 5, and section 3.1, item 4). Notebook 07 ran on Colab on that day, see the results of the Colab benchmark above. Notebooks 00 to 06, 08 and 09 have not run on Colab.
- Closed on 17 Dec 2026: the guideline asks for Pareto-optimal trade-off curves. `accuracy_vs_latency` now draws the Pareto front in both panels, and the new figure `accuracy_vs_size` shows the accuracy against the storage of the weights and against the GFLOPs, with their fronts (`trade_off` and `pareto_front` in `edgedet.report.figures`). A run that was trained again with a smaller learning rate is left out of these figures (`trained_again` in `configs/report.yaml`).
- Closed on 17 Dec 2026: the paper is double-column. The figures are drawn at their printed width, 7.25 in for the whole text and 3.5 in for one column (`FULL` and `COLUMN` in `edgedet.report.figures`, from the 522 pt and 252 pt of `elsarticle` with the option `5p`, to be checked in Overleaf with `\the\columnwidth`). `pruning_recovery` and `accuracy_vs_gflops` are one column wide, the others span the text. A table with more than five columns is written as `table*`. The new table `summary` has one row for each model: accuracy, storage, GFLOPs, TensorRT latency, throughput, GPU memory, energy and CPU latency. It is the table that the rubric asks for first.
- Closed on 17 Dec 2026: notebook 09 runs without a Roboflow key. `edgedet.data.build.available_sources` says whether the landing-area set can be had (a built dataset, a copy of the export or a key). Without it the dataset holds the VisDrone images only, the accuracy is measured on them and compared with the VisDrone values of the repository, and the frames of the landing video are left out. Tables, figures, latency and the synthetic flight do not need the key. Publishing the landing test frames next to the weights would make the key unnecessary altogether. That is a question of their license (CC BY 4.0 as stated by the uploader, see `DATA.md`) and the author's decision. Not tested on Colab.
- For the paper and not for the repository: abstract of 150 to 250 words with the speed-up and the accuracy cost as numbers, 1 to 7 keywords, 3 to 5 highlights of at most 85 characters, the sub-15 W context in the introduction, a deployment roadmap in the conclusions, the CRediT statement, the declaration of generative AI use, the data availability statement, numbered references with LTWA journal abbreviations. The file is named `ECE568_FinalPaper_Track1_TeamName.pdf`. The link of the repository stands on the title page and the link of the video on the first page. The video is at most 5 minutes, or the paper is presented in person.

Fixed on 17 Dec 2026, by the author:

- The weights are published. The author left the place to Claude (GitHub or Hugging Face). They are the release `weights-v1` of the repository: the 18 files of `configs/bench.yaml` and `SHA256SUMS.txt`, 242 MB. `release` in `configs/bench.yaml` holds the address, and `find_weights` was tested with two downloads on the laptop. The checkpoints hold no account name and no key: their stored paths are `/kaggle/working/...` and `/kaggle/temp/...`. Notebooks 07 and 09 no longer need the weights in Google Drive.
- The paper is written in the Claude web project, which proposed four additions on 17 Dec 2026. The author asked for all of them: notebook 07 on Colab, the 20 % pruning stage without the teacher, W4A8 with `lr0` 0.001, and confidence intervals on the test images.
- Control without the teacher (`control` in `configs/prune.yaml`, `edgedet.prune.steps.control`, a cell in notebook 04): the run `yolo26s_p20_noteacher` starts from `start.pt` of `yolo26s_p20`, the pruned model right after the channels were removed, and has the options of that stage (20 epochs, `lr0` 0.01, mosaic off in the last 3). Only the teacher is missing. Started on 17 Dec 2026 on `werthercbc` (`edgeai-04-pruning-control`, commit `e7d2142`), with `start.pt` and `pruning.json` copied unchanged from the output of the pruning session into the private dataset `werthercbc/edgeai-control-inputs`. What it can show: what the teacher adds to the recovery of one pruning stage. It cannot show what the teacher adds over the whole chain.
- 4-bit runs with the smaller learning rate (`schemes` in `configs/quant.yaml`): `yolo26s_p20_svd80_w4a8_lowlr` and `yolo26s_p20_svd80_w4a4_lowlr`, both with `lr0` 0.001 and everything else as before. The web project asked for W4A8. W4A4 was added by Claude, to whom the author had left that run on 16 Dec 2026, so that the three bit widths can be compared at one learning rate. Started on 17 Dec 2026 on `werthercbc` (`edgeai-06-lsq-w4-lowlr`, commit `e7d2142`), one after the other in one session.
- The results of the two 4-bit runs are not read yet.

Results of the control without the teacher, read on 17 Dec 2026 (`results/prune/kaggle_val.json`, `kaggle_test.json`, `results/train/yolo26s_p20_noteacher.json`, table `teacher`, figure `teacher`). One Kaggle session on `werthercbc` (`edgeai-04-pruning-control`, commit `e7d2142`, 20 epochs in 1.0 hours). The record of the run has the options of `yolo26s_p20` without the weight of the distillation loss, and no teacher.

- mAP@0.5 and mAP@0.5:0.95 without the teacher, and with it in brackets. Validation, NMS head: 0.820 and 0.654 (0.824 and 0.650). Validation, one-to-one: 0.809 and 0.643 (0.814 and 0.636). Test, NMS head: 0.784 and 0.626 (0.780 and 0.616). Test, one-to-one: 0.782 and 0.618 (0.776 and 0.606). VisDrone part of the test split, NMS head: 0.580 (0.577).
- The teacher adds nothing that these runs can show. In mAP@0.5 the two runs are 0.004 to 0.006 apart, with the run without the teacher behind on the validation split and ahead on the test split. In mAP@0.5:0.95 the run without the teacher is ahead on both splits and both heads, by 0.004 to 0.012. All of this is at the noise level of one seed. The interval of the difference on the test images comes from the intervals session.
- The curves differ more than the end values. Without the teacher the validation mAP@0.5 is 0.791 after epoch 2 and between 0.80 and 0.82 from epoch 7 on, and its best epoch is the last one (0.820). With the teacher it is below 0.80 for the first ten epochs, peaks at 0.824 in epoch 13 and ends at 0.804. `best.pt` of the run with the teacher is that peak, so the 0.824 of the chain is the best of a curve that moves more.
- The run without the teacher needs 1.0 hours and the run with it 1.7.
- What this means for the paper. The decision of 7 Dec 2026 to reuse the distillation loss in every fine-tuning stage is not supported by a measurement: at the one stage that was tested, the recovery is as good without the teacher and costs 40 % less training time. Together with the gain of 0.003 from the distillation itself (0.798 to 0.801, teacher 0.018 above the student), distillation is the technique of the four with the smallest measured effect in this study. The paper should report the control and say so. It should not claim that the teacher helps the recovery.
- What the control does not show: the later stages (SVD, LSQ) and the whole chain without the teacher. One stage, one seed.
- The weights of the control are `yolo26s_p20_noteacher.pt` in the weights folder of the laptop. They are added to the release together with the two 4-bit runs.

Results of the confidence intervals, read on 17 Dec 2026 (`results/bench/intervals.json`, tables `intervals_all` and `intervals_visdrone`, figure `differences`). One Kaggle session on `werthercbc` (`edgeai-07-intervals`, commit `3f92d35`, about 35 minutes): ten models, both heads, the 2,077 test images, 1,000 resamples with seed 0. The weights came from the public release, and those of the control from the attached output of its session. The values of the whole split are equal to the accuracy files. The values of one source differ from them by up to 0.0001, because the accuracy files validate each source as a dataset of its own with other batches.

- Each line gives the difference in mAP@0.5, first model minus second, and its 95 % interval, for the NMS head and then for the one-to-one head. All test images unless a line says otherwise.
- Last model of the chain against the 8-bit YOLO26n: +0.016 (+0.013 to +0.021) and +0.023 (+0.016 to +0.027). In the VisDrone part +0.031 (+0.028 to +0.034) and +0.035 (+0.031 to +0.038). This answers the question whether 0.768 against 0.752 is a real difference on these images: it is. Against the unquantized YOLO26n: +0.011 (+0.008 to +0.015) and +0.015 (+0.010 to +0.019).
- Distillation, the distilled YOLO26s against YOLO26s: +0.003 (+0.000 to +0.008) and +0.008 (+0.003 to +0.011). In the VisDrone part +0.005 and +0.013. Small, and mostly a gain of the one-to-one head.
- Pruning 20 % against the distilled model: -0.021 (-0.025 to -0.017) and -0.023 (-0.027 to -0.019). SVD 0.80 against pruning 20 %: -0.017 (-0.023 to -0.015) and -0.024 (-0.029 to -0.018). In the VisDrone part each of the two steps costs 0.029 to 0.030 with both heads.
- 8 bits against the unquantized start: +0.005 (+0.004 to +0.011) and +0.010 (+0.005 to +0.015). On these images the 8-bit model is a little better than its start. It had 12 more epochs.
- The teacher in the recovery, pruning 20 % with the teacher against without: -0.004 (-0.007 to +0.001) and -0.006 (-0.010 to -0.001). In the VisDrone part -0.003 and -0.001. The interval includes zero or lies on the side of the run without the teacher. No reading of these numbers lets the teacher help.
- Pruning 40 % against pruning 20 % with SVD 0.80: -0.007 (-0.011 to -0.001) with the NMS head and +0.001 (-0.006 to +0.006) with the one-to-one head. Equal through the head that is timed, and the factorized model 0.007 ahead with the NMS head.
- YOLO26n against pruning 60 %: +0.026 (+0.022 to +0.033) and +0.025 (+0.018 to +0.031). The small model trained directly is clearly ahead of the compressed model of the same latency.
- 8 bits on YOLO26n: -0.005 (-0.009 to -0.002) and -0.008 (-0.012 to -0.003).
- The landing part alone separates almost nothing. Its intervals are 0.05 to 0.10 wide, for example +0.030 (-0.026 to +0.074) for the distillation. Only YOLO26n against pruning 60 % lies clear of zero there. This puts a number on the earlier reading that differences between neighbouring models in the landing part are noise. The interval tables therefore show all images and the VisDrone part.
- Limits, to be stated with every use: an interval covers the choice of the test images, not a second training run. Each setting was trained once, and a validation curve moves by about 0.01 from epoch to epoch. A difference of 0.005 with an interval that excludes zero is real for these weights on these images. It is not shown to be real for the method.
- The file holds the 1,000 values of every model, head and part, so other pairs need no new measurement: add the pair to `intervals` in `configs/report.yaml` and build the report. A pair with a model that is not in the file needs notebook 07.
- The file was written again on the laptop with every list of numbers on one line (`write_results`), 0.48 MB in place of 1.2 MB. Its content is equal to the file of the session.

Written on 17 Dec 2026, for the confidence intervals (`edgedet.bench.intervals`, `intervals` in `configs/bench.yaml` and `configs/report.yaml`, a section in notebook 07, `tests/test_intervals.py`).

- A model is validated once on the test split by a validator of Ultralytics whose metrics object also keeps, for every image, the confidence, the class and the correctness at IoU 0.5 of each detection and the classes of the labelled objects. From these the mAP@0.5 is computed with the arithmetic of Ultralytics (precision envelope, read at 101 recall values). `validate` stops with an error if its value for the whole split differs from the reported one by more than 1e-6.
- A resample draws, within each source, as many images as the source has, with replacement. A draw is a count for each image, and a detection counts as often as its image was drawn. This gives the same value as writing the drawn images out (tested). 1,000 resamples, seed 0. The draws depend only on the sorted image names, so every model, in any session, is measured on the same draws.
- The interval of a difference between two models is the percentile interval of the differences draw by draw. The result file `results/bench/intervals.json` holds the 1,000 values of each model, head and part (all images, each source), so the report can compare any two measured models without a GPU. The pairs are listed in `configs/report.yaml`.
- Limits to state in the paper: the intervals cover the choice of the test images, not a second training run with another seed. Frames of one landing video are alike, so the images are less independent than the bootstrap assumes, and the intervals are rather too narrow for the two landing classes. The VisDrone part is the safer reading.
- The values do not depend on the machine, so notebook 07 measures only the models that `results/bench/intervals.json` of the repository does not hold yet. On the laptop CPU one resample over about 800,000 made-up detections took 23 ms, which is about a minute for the three parts of one model and head.

Written on 15 Dec 2026, for the SVD stage (`configs/svd.yaml`, `edgedet.lowrank`).

- A dense 1x1 or 3x3 `Conv` becomes a k x k convolution with r filters and a 1x1 convolution (`LowRankConv`). The second half is the original Ultralytics `Conv` with its convolution exchanged, so `fuse()` still merges the batch normalization. Depthwise convolutions and the twelve final prediction convolutions are not factorized.
- The rank is the smallest r that keeps the share `energy` of the squared singular values, raised to a multiple of 8. A layer is factorized only if it loses at least `min_saving` (20 %) of its weights. The two layers are smaller only below a break-even rank: half of the channels for a 1x1 layer with equal input and output, 90 % for a 3x3 layer.
- Design check on the COCO weights of YOLO26s (coco128, CPU, mAP@0.5 before fine-tuning and with new batch-normalization statistics, 0.754 unchanged). The weights are far from low rank. With `min_saving` 0.2: energy 0.95 factorizes no layer, 0.90 gives 15 layers, 92 % of the GFLOPs and 0.722, 0.85 gives 55 layers, 80 % and 0.397, 0.80 gives 89 layers, 69 % and 0.048. Without `min_saving`, energy 0.90 gives 75 layers, 86 % and 0.498.
- Two weighted forms of the SVD were tried and dropped, because the plain weights were better at the same size. Weighted by the batch-normalization scale: 0.520 at 96 % of the GFLOPs, plain 0.718 at 97 %. Weighted by the root mean square of the input channels: 0.648 at 96 %.
- On the laptop CPU the factorized models were not faster in PyTorch (131 ms unchanged, 130 to 148 ms factorized). Fewer FLOPs but more layers. The ONNX Runtime and TensorRT measurements have to show whether SVD pays in latency at all. This may be the weakest of the four steps, and the paper should say so if the measurements confirm it.
- These numbers are from scratch scripts on the COCO weights. They guide the design and do not enter the paper.
- `edgedet.stage` holds what pruning and factorization share after they have changed a model: new statistics, saved start weights, accuracy before training, fine-tuning with the teacher and the size check. `edgedet.prune.steps` and `edgedet.lowrank.variants` both call it (the pruning steps since 15 Dec 2026, after their Kaggle chain had finished).

Written on 15 Dec 2026, for the LSQ stage (`configs/quant.yaml`, `edgedet.quant`) and the benchmark (`configs/bench.yaml`, `edgedet.bench`). Checked on the laptop CPU only. The start model of the LSQ stage is provisional until the SVD run has finished.

- Every `nn.Conv2d` becomes a `QuantConv2d` that quantizes its input (one step for the tensor) and its weight (one step for each output channel). The steps are parameters with one dimension, so MuSGD trains them with its SGD part and not with Muon, which takes every parameter with two or four dimensions. Weight decay applies to them. Over a 12-epoch run it would shrink a step by about 1 % if no gradient acted on it.
- The quantizer is one autograd operation with its own gradients (`RoundWithStep`). Written with ordinary tensor operations it kept five tensors of the size of its input, and the first GPU rehearsal ran out of the 15 GB of a T4 in the first training batch (two T4s, batch 16, 960 px, with the teacher). Activations that arrive in half precision stay in half precision.
- Ranges are signed and have no offset, also for activations, because TensorRT accepts only such ranges. A weight range leaves out the lowest code and mirrors exactly. With 4-bit activations this leaves 7 positive levels. An unsigned range would use the 4 bits better, but the inputs of the attention block and of the second half of a factorized layer are signed. The paper should name this as a limit of the 4-bit results.
- Batch normalization stays a layer of its own during training, as in the built-in QAT. Ultralytics folds it before validation and export (`fuse_conv_and_bn`) and multiplies a per-channel weight range that it finds under `weight_quantizer.amax`. `Quantizer.amax` offers the range under this name, so the codes stay the same after folding.
- First steps. Weights: largest weight of the channel divided by the highest code. Activations: the LSQ value 2 mean|v| / sqrt(high), limited to the step that covers the largest value. Check on the COCO weights of YOLO26n (coco128, CPU, mAP@0.5 and mAP@0.5:0.95 before any training, 0.652 and 0.489 unquantized): with the LSQ value for both, W8A8 gave 0.499 and 0.233. The loss came from the weights of the head, where the LSQ value clips the largest weights of a channel. With the first steps above W8A8 gives 0.642 and 0.471, W4A8 0.053 and W4A4 0.000. The 4-bit variants start from an almost untrained state, like a heavy pruning step.
- The first convolution and the twelve final prediction convolutions keep 8 bits in every variant.
- Export: outside training a quantizer calls `torch.fake_quantize_per_tensor_affine` or `..._per_channel_affine`, which the TorchScript ONNX export of Ultralytics writes as QuantizeLinear and DequantizeLinear nodes. An 8-bit model therefore exports through the usual `model.export(format="onnx")`. On YOLO26n all 102 convolutions of the exported graph read a dequantized input and a dequantized weight, and ONNX Runtime gives the accuracy of the PyTorch model (0.645 and 0.647 mAP@0.5 at batch 1). The export refuses other bit widths.
- Two equal quantized models do not give equal outputs. A float difference of 1e-6 moves a few values across a rounding border, each by one step, and later layers multiply the effect. Fused against unfused and ONNX Runtime against PyTorch differ by about 2 px in the mean box coordinate over all anchors, with the same mAP. Tests compare single layers or the accuracy, not the outputs of a whole model.
- ONNX Runtime does not run the Q/DQ file faster on a CPU. On the laptop (YOLO26n, 640 px, 4 threads, onnxruntime 1.32) the unquantized file took 34 ms, the Q/DQ file 52 ms and the file from the post-training INT8 export of Ultralytics 67 ms. The optimized graphs keep float convolutions and add the conversion nodes. Quantizing the output of every convolution as well gave 8 integer convolutions of 102 and 66 ms, because ONNX Runtime also wants a quantized bias and quantized activation functions. The benchmark still measures ONNX Runtime INT8, and the paper reports what Colab shows. A CPU speed-up from 8 bits would need another runtime, for example OpenVINO.
- The benchmark exports and times the one-to-one head, so the timed file gives the final boxes. Each measurement runs in a process of its own, for a clean GPU memory reading. TensorRT engines are built with the Ultralytics helper `onnx2engine`: FP16 for a model without quantizers, INT8 from the Q/DQ graph without calibration. 
- GPU rehearsal on Kaggle with two T4s (15 Dec 2026, `edgeai-06-07-rehearsal`, commit `46c4b24`): a W8A8 variant of `yolo26s_p20` trained for one epoch on 5 % of the data with the teacher on both GPUs (7.4 GB per GPU), and the benchmark ran in every runtime. Right after the quantizers were put in, the model had 0.813 mAP@0.5 on the validation split, against 0.824 without them. The INT8 engine gave the accuracy of the PyTorch model through the same head (0.768 and 0.765 mAP@0.5), so TensorRT executes the learned steps. Latency at 960 px and batch 1 with short loops: PyTorch FP32 24.4 ms, TensorRT FP16 5.7 ms, TensorRT INT8 5.4 ms. On this GPU 8 bits are hardly faster than FP16. ONNX Runtime on two CPU threads: 208 ms for the unquantized file and 313 ms for the Q/DQ file, as on the laptop. Building an engine took 2.5 to 4 minutes. These are rehearsal numbers of a model that is not a result.
- Not written: post-training quantization and the built-in QAT as rows of an INT8 comparison (the fourth ablation candidate). `edgedet.post`, notebook 08 with `edgedet.report` and notebook 09 were written on 16 Dec 2026, see their notes below.
- These numbers are from scratch scripts on the COCO weights. They guide the design and do not enter the paper.

Written on 16 Dec 2026, for the state outputs (`configs/post.yaml`, `edgedet.post`). The rules were read again in the technical specification (p. 9 to 15 for the states, p. 26 to 31 for the result format and the scoring). Checked on the laptop CPU only.

- Landing state (`landing.py`), from the boxes of one frame. An area is suitable only if its box does not reach the image border (the whole disc is in the frame) and no vehicle or person box reaches into the disc. The disc is the ellipse inside the box of the area, made 5 % larger, so that an object right beside it counts (Figure 11 of the specification). A person in a corner of the box but outside the ellipse does not count.
- Limit of the landing state: the detector knows vehicles and people only. An object of no class on the disc, such as the coat in Figure 10, is not seen.
- Camera motion (`camera.py`): one homography between two neighbouring frames. ORB points outside the boxes of vehicles and people, matched by their descriptors with a cross check, fitted with RANSAC. Both frames are reduced to 640 px on the longer side, 1500 points each.
- Motion state (`motion.py`): each vehicle is a track that remembers the centres of its box in the last frames. The centres are redrawn into every new frame with the homography. The shift is the distance between the oldest and the newest centre divided by the square root of the box area. Moving as soon as the shift reaches 0.25, stationary after a whole window of 4 frames below it. A new track starts as stationary. A box that is cut by the frame is not used. Boxes are paired with tracks by the nearest centre, up to 1.5 box sizes.
- `frames.py`: `FrameStates.update(image, boxes, classes)` gives both states frame by frame, `detected_objects` writes the fields of Figure 17 of the specification (a draft format, as the specification says), `draw` paints the states into a frame for the video.
- Real frames for the checks: the landing videos of the Roboflow export, 4K, neighbouring frame numbers. They are much farther apart in time than the 7.5 frames per second of the competition: between two of them the image centre moves by 190 to 280 px in the median and by up to 1470 px.
- First version with the Lucas-Kanade optical flow: no homography for 17 to 31 % of these pairs (36 of 118 in `13sbt-DJI_0126`), because the points could not be followed that far. ORB matching finds one for all but 0 to 2 pairs of a video (118 to 294 pairs each).
- Check without state labels: a landing area does not move on the ground. Over five videos the centre of its label box moves by 0.58 to 0.96 box sizes between two frames in the median. After the camera motion is removed, 0.012 to 0.025 in the median and 0.04 to 0.32 at the 95th percentile.
- Limit of the motion state: one homography holds for one plane. In a low flight over trees or roofs it fits the tree tops or the roofs, and everything on the ground seems to move. The largest remaining shifts of the check (up to 1.1 box sizes) are such frames, and parked cars beside buildings were called moving. A motion fitted to the matched points nearest to each object was tried and dropped: with the whole-frame homography as its fallback, the share of pairs above 0.25 changed from 6.9 to between 4.9 and 6.7 % in the worst video and by at most 1.3 points, up or down, in the others.
- Our data has no labels for the two states, so their accuracy cannot be measured, and the effect of a wrong state on the AP (specification, p. 29) cannot be scored. The motion rules are tested on synthetic flights (`tests/test_post.py`), and the real frames are too far apart to stand for a 7.5 frames per second video. The paper can describe the method, show frames and name these limits. It must not give an accuracy for the states.
- Time: 23 to 25 ms for a 4K frame in the median on the laptop CPU, added to the time of the detector. End to end with `yolo26s_p20_svd80_w8a8_lowlr` on the 121 frames of `13sbt-DJI_0126`: 245 area boxes, 143 of them suitable. The label boxes of the same frames give 233 and 128.
- Equations for the paper: the homography that maps a ground point of the previous frame into the current one, the shift of a track in box sizes with its threshold, and the ellipse test of the landing state.
- These numbers are from scratch scripts on the laptop. They guide the design and do not enter the paper.

Written on 16 Dec 2026, for the tables and figures (`configs/report.yaml`, `edgedet.report`, notebook 08).

- Notebook 08 measures nothing. `edgedet.report.build` reads the JSON files under `results/` of the repository and writes `results/tables/` (one `.tex` with booktabs and one `.csv` for each table, and all tables in `tables.md`) and `results/figures/` (each figure as `.png` and `.pdf`). On the laptop it writes into the repository, on Colab and Kaggle into the output folder of the session. It ran on the laptop on 16 Dec 2026, and its output is committed. Building twice gives the same files.
- `configs/report.yaml` names the runs of the chain, the rows of the main table, the label of every run and the split of the main table (test).
- Tables: `accuracy_test`, `accuracy_val` (teacher, chain, YOLO26n as trained and with 8 bits: both heads and the four classes), `sources_test` (VisDrone part and landing part), `pruning`, `factorization`, `quantization` (the three ablations, each with the accuracy right after the step), `training` (epochs and hours of every run, 414 epochs and 32.9 training hours on two T4s in total), `dataset`.
- Figures: `chain_per_class` (change of the AP@0.5 of each class along the chain, both heads, test split), `chain_training` (validation accuracy during the 110 epochs that led to the last model, with the drop after each compression step), `pruning_recovery`, `accuracy_vs_gflops` (pruning levels and SVD variants at the same cost), `learning_rate` (the two W8A8 runs).
- The benchmark is there since 17 Dec 2026 as `results/bench/kaggle.json`. With it the tables `sizes` and `benchmark` and the figures `latency` and `accuracy_vs_latency` are built, 10 tables and 7 figures in total, and the accuracy of a model comes from the benchmark files. If `results/bench/colab.json`, `colab_val.json` and `colab_test.json` are committed, they are used in place of the Kaggle files. Then notebook 08 has to run again and its output has to be committed again.
- The names in `accuracy_vs_latency` and `accuracy_vs_gflops` are placed by `write_names` in `edgedet.report.figures`. For each point it tries eight places around it and takes the first where the name touches no point, no line and no other name. A name that finds no place gets the first choice in a new round. With the real latencies the fixed places of the first version put names on top of each other.
- The ablation figures use the validation split, because the six pruning steps were measured there and only the reported levels on the test split. The main table and `chain_per_class` use the test split.
- `chain_training` shows the validation during the training (EMA weights, half precision), so its values differ a little from the tables, which come from `edgedet.bench.accuracy` with `best.pt`.
- The colours and the look of all figures are in `edgedet.utils.plots`. The dataset figures of notebook 01 use it too.
- `tables.md` is the file to read for the paper text. The paper takes its numbers from the tables, not from this file.

Written on 16 Dec 2026, for notebook 09 (`configs/reproduce.yaml`, `edgedet.report.reproduce`, `edgedet.post.demo`) and for the benchmark run.

- Notebook 09 has four parts: the tables and figures from the result files (as notebook 08), the accuracy of the eight models of the main table measured again on the test split through both heads, the latency of three models (`yolo26s`, the last model of the chain, `yolo26n`) measured again in the runtimes of the benchmark, and the two state outputs on frames. Each measurement stands next to the stored value. The new values go to `results/reproduce/` of the session and are not part of the paper.
- To stay within an hour it builds only the test split of the dataset and validates over all images of the split, without the two sources. `edgedet.bench.accuracy.evaluate` has `groups` for this, and `edgedet.bench.run.benchmark` has `folder` for the separate result file.
- The state outputs in notebook 09: the last model of the chain on the first 24 frames of the test video `13sbt-DJI_0126` (landing state on real frames), and a synthetic flight with one parked and one driving vehicle patch (motion state). The synthetic flight is used because our data has no video with moving vehicles at 7.5 frames per second. The paper and the video have to say that the motion state is shown on synthetic frames.
- The weights come from the release named in `configs/bench.yaml` (`release`, empty until 17 Dec 2026, when the weights were published as `weights-v1`).
- Found while writing it: the weights folder (`runs/weights`) is also where Ultralytics keeps the COCO weights that it downloads, and `yolo26n.pt` is the name of such a file and of a run. `find_weights` now takes a file from this folder only if its model has the four classes of this project, and released weights are downloaded into `runs/release`. On the laptop the folder holds the COCO files `yolo26n.pt` and `yolo26s.pt`.
- `configs/bench.yaml` has `accuracy_only`: the pruning steps at 10, 30 and 50 % are validated on both splits in notebook 07 without a latency measurement, so that the pruning ablation has all six steps on the test split.
- Rehearsal of notebook 09 on Kaggle with two T4s (16 Dec 2026, `werthercbc/edgeai-09-rehearsal`, commit `76fa81f`, weights from the private dataset in place of the release): the whole notebook ran in 27 minutes. All 16 accuracy values (eight models, both heads, test split) are equal to the stored ones to three decimals. Both demo pictures were written, and the synthetic flight gave stationary for the parked and moving for the driving vehicle. Colab has one T4 and two CPU cores and will be slower. Not measured there.
- Latency in that rehearsal session, not results: YOLO26s 30.2 ms in PyTorch FP32, 6.4 ms in TensorRT FP16 and 277 ms in ONNX Runtime. The last model of the chain 5.6 ms in TensorRT INT8 and 241 ms in ONNX Runtime INT8. YOLO26n 11.7, 3.4 and 92 ms. In this session the last model of the chain needs 1.6 times the TensorRT time and 2.6 times the CPU time of YOLO26n. The benchmark of notebook 07 gives the numbers for the paper.
- The benchmark was started on 16 Dec 2026 at 19:06 UTC on Kaggle, on the second account of the author (`werthercbc/edgeai-07-benchmark`, commit `e78cde6`, two T4s, weights from the private dataset `werthercbc/edgeai-bench-weights`). The author asked to start it, and Claude cannot run a Colab session for him. It finished the same evening, and its results are read above. The decision of 7 Dec 2026 that the numbers of the paper come from Colab is unchanged: `bench_platforms` in `configs/report.yaml` is `[colab, kaggle]`, so the tables and figures show the Kaggle benchmark until a Colab benchmark is committed, and the captions name the machine. If the paper uses the Kaggle numbers, it has to say Kaggle, and this file has to record that decision.

## Tooling facts checked on 7 Dec 2026

Confirm each of these against the installed version in the first Colab run, then pin that version in `requirements.txt` and do not upgrade mid-project.

- YOLO26 is the current Ultralytics generation. Both heads are trained (one-to-many with NMS, one-to-one without NMS) and DFL is removed. Check which head validation and export use by default in the pinned version, and report both.
- Knowledge distillation is built in: `model.train(..., distill_model="teacher.pt", dis=6.0)`. It matches the three neck feature maps that feed the detection head, through a projector of two 1x1 convolutions, with an L2 loss weighted by the teacher's class score. Teacher and student must be from the same family and share the same class list. Whether it accepts a pruned or factorized student is not documented, so test it.
- INT8 QAT is built in from v8.4.143: `model.train(..., quantize=8)`. It runs on NVIDIA Model Optimizer and exports Q/DQ nodes to ONNX and TensorRT without calibration data. Only 8 bits is documented, and the description (calibrated ranges) does not match LSQ's learned step size. Read the source before describing it. Use it as the reference INT8 baseline and as a model for the export path.
- There is no built-in structured pruning. Torch-Pruning ships one YOLO example, for YOLOv8, pinned to an old ultralytics commit. No working YOLO11 or YOLO26 example was found. This is the main engineering risk of the project.
- Datasets. `VisDrone.yaml` downloads and converts VisDrone2019-DET (6,471 train, 548 val, 1,610 test-dev images). The landing-area classes come from the Roboflow Universe project `deneme-sbiqr/uai-uap` (changed on 13 Dec 2026, see the dataset facts below).

Confirmed on 13 Dec 2026 in the source of ultralytics 8.4.236 and with CPU runs on coco8. GPU runs are still to be done with `notebooks/00_env_check.ipynb`.

- Heads: validation and export use the one-to-many head with NMS by default (`nms=None`). `nms=False` selects the one-to-one head. Report both.
- Distillation: works. The loss is the squared feature error, weighted at each position by the teacher's highest class score and normalized by the sum of these weights and the channel count. It is summed over the three neck levels and multiplied by `dis`. The teacher scores come from the average of the logits of its two heads. The wrapper takes any student module the trainer holds, so a pruned student looks possible.
- Built-in QAT: works and exports Q/DQ nodes. It is not LSQ. ModelOpt calibrates the ranges once on 8 batches and then keeps them fixed. The output layers of the detection head stay in floating point.
- On a CPU, SPPF skips its max-pooling module, so a quantizer attached to that module never sees data. The LSQ code has to handle this too.
- Multi-GPU training sends the trainer class, the callbacks and the model object to the worker processes. A modified model can therefore be trained on both Kaggle GPUs.
- `optimizer=auto` picks MuSGD above 10,000 iterations and AdamW below. Short fine-tuning runs would silently switch, so set the optimizer explicitly.

Confirmed on 14 Dec 2026:

- Distillation and resume: a training checkpoint keeps the student and the projector, not the teacher. On resume the teacher is loaded again from `distill_model`, and this argument may be given again with a new path. `best.pt` and `last.pt` hold the student alone. A CPU test stops and continues such a run (`tests/test_kd.py`).
- Kaggle queue: a GPU session with the 3.72 GB output of notebook 01 attached stayed in the queue for hours. Sessions without attached data started within seconds. The long runs are therefore started as script versions of the notebooks that build the dataset inside the session. The code cells are unchanged.

Pruning feasibility, checked on 14 Dec 2026 on a CPU with torch-pruning 1.6.1 and the COCO weights. First task 6 is done, the fallback is not needed.

- Torch-Pruning traces the unchanged YOLO26s, but it follows the `chunk` in C3k2 with wrong channel positions, and pruning stops with an index error in all eight C3k2 blocks. `edgedet.prune.blocks.C3k2Split` writes the first convolution as two convolutions. The outputs agree to 1e-9 in double precision, and the mAP on coco8 is the same. Nothing else had to be rewritten.
- Left unpruned: C2PSA (layer 10), the PSABlock inside the last C3k2 (layer 22) and the twelve final prediction convolutions. The trace runs in evaluation mode, because in training mode the head detaches the features for the one-to-one branch and the trace would miss that link.
- 20 % of the channels of every group: 10.01 M to 7.09 M parameters and 23.1 to 15.4 GFLOPs at 640 px (Ultralytics counter, unfused model with both heads). 40 %: 4.79 M and 9.6 GFLOPs.
- The removal is consistent: the model with the chosen channels set to zero and the model with these channels removed give the same output (`tests/test_prune.py`).
- Training: `model.train()` builds a new model from the YAML and would drop the pruned layers. `edgedet.prune.trainer.KeepModelTrainer` overrides `get_model` and keeps the object (`Run(keep_model=True)`). On a CPU a pruned YOLO26n trains, stops, continues, takes a teacher, validates and exports to ONNX. Not tested yet: two GPUs.
- After pruning the batch-normalization statistics are outdated. With them the mAP@0.5 on coco128 is 0.000 for every measure and schedule tried, also at 2 % (YOLO26s, 0.754 before). `edgedet.prune.batchnorm.recalibrate_batchnorm` measures them again without training.
- With new statistics and no fine-tuning (YOLO26s, coco128, mAP@0.5): weight L2 0.304 at 10 %, 0.033 at 20 %, 0.000 at 40 %. BN scale 0.168, 0.008, 0.000. The smallest BN scale of YOLO26s is 0.059, so no channel is close to unused. One-shot pruning at 20 % or more therefore starts the fine-tuning from an almost untrained state. To be decided with GPU runs: one-shot or stepwise pruning (for example 10 % per step with a short fine-tuning in between).
- These numbers are from scratch scripts on the COCO weights. They guide the design and do not enter the paper.

Dataset facts, checked on 13 Dec 2026 on the downloaded files:

- The first Roboflow candidate, `teknofest-2023/uap-uai-alanlari-veri-seti`, is not usable for evaluation: 487 frames of one stadium, stretched to 640 x 640, with a random split over neighbouring frames. Both landing classes would reach almost perfect scores for every model.
- It is replaced by `deneme-sbiqr/uai-uap` version 2: about 20 videos, original resolution, vehicles and people labelled too. The split follows the place (`configs/dataset.yaml`).
- VisDrone gives riders the class `people`. A `people` box that lies to at least 30 % on a two- or three-wheeler is joined with it. `pedestrian` boxes near a two-wheeler are people standing beside it.

Pages to read before coding:

- https://docs.ultralytics.com/models/yolo26/
- https://docs.ultralytics.com/guides/knowledge-distillation
- https://community.ultralytics.com/t/new-release-ultralytics-v8-4-143/2208
- https://docs.ultralytics.com/datasets/detect/visdrone
- https://docs.ultralytics.com/guides/raspberry-pi
- https://github.com/VainF/Torch-Pruning/blob/master/examples/yolov8
- https://github.com/JasonSloan/yolov11-prune (BN-scale pruning for YOLO11, lists the parts that cannot be pruned)

## What has to be written

1. `data`: one 4-class YOLO-format dataset built from VisDrone and the Roboflow set, with statistics (instances per class and split, box-size histogram) and sample grids. The class mapping sits in one YAML file so it can change after review.
2. `kd`: a thin wrapper around the built-in distillation, plus the loss written out from the installed source so the paper can state it exactly.
3. `prune`: channel pruning with a dependency graph (Torch-Pruning). Expected work: an equivalent rewrite of the C3k2 split so channels can be traced, the attention block (C2PSA) and the final prediction convolutions left unpruned, and a trainer that accepts an already modified model object in place of rebuilding it from YAML. Fallback: L1 or BN-scale pruning limited to the inner channels of the bottleneck blocks, which have no cross-layer coupling.
4. `lowrank`: truncated SVD of 1x1 and 3x3 convolutions into two layers, rank chosen by singular-value energy, then fine-tuning.
5. `quant`: LSQ quantizers at 8 and 4 bits with the LSQ gradient scale, symmetric ranges so TensorRT accepts the graph, per-channel steps for weights and per-tensor steps for activations, and export to ONNX Q/DQ so TensorRT and ONNX Runtime run the learned scales.
6. `post`: vehicle motion state and landing-area suitability. Planned approach: motion from tracking with camera-motion compensation, suitability from box overlap and a frame-boundary test. The rules themselves come from the technical specification; change the approach if the specification defines them differently.
7. `bench`: one script that produces every row of the paper's tables.

## Measurement protocol

All reported numbers come from Colab T4 sessions. For each model variant record:

- mAP@0.5 overall and per class, and mAP@0.5:0.95, on the fixed validation split;
- parameters, FLOPs, file size;
- GPU: PyTorch FP32, TensorRT FP16 and TensorRT INT8 (Q/DQ), with batch-1 latency (median and p95 after warm-up), throughput, peak VRAM, average power from NVML and energy per frame;
- CPU: ONNX Runtime FP32 and INT8 on the Colab CPU with a fixed thread count, as the edge proxy.

Each run writes one JSON under `results/<experiment>/` with the config, package versions, GPU and CPU names, seed and git commit. Tables and Matplotlib Pareto figures are generated from those files only.

The paper needs at least three ablations: pruning ratio (20, 40, 60 %), bit width (W8A8, W4A8, W4A4) and SVD rank (energy thresholds). A fourth candidate is the INT8 comparison of post-training quantization, the built-in QAT and LSQ.

## Layout

```
CLAUDE.md
README.md
DATA.md             dataset sources, versions and licenses
LICENSE
pyproject.toml
requirements.txt
.gitattributes      LF line endings for .py, .ipynb, .yaml, .md
configs/            dataset and experiment YAML files
docs/               course and competition PDFs, git-ignored
src/edgedet/
  data/             VisDrone remap, Roboflow merge, statistics
  kd/               distillation wrapper and loss notes
  prune/            channel pruning
  lowrank/          SVD factorization
  quant/            LSQ quantizers and Q/DQ export
  post/             motion-state and landing-suitability rules
  bench/            accuracy, latency, throughput, VRAM, energy, FLOPs, size
  report/           tables and figures, built from the files under results/
  utils/            paths for Colab, Kaggle and local runs, logging, the look of the figures
notebooks/
  00_env_check.ipynb
  01_dataset_build.ipynb
  02_baselines.ipynb
  03_distillation.ipynb
  04_pruning.ipynb
  05_svd.ipynb
  06_lsq_qat.ipynb
  07_benchmark_t4.ipynb
  08_figures.ipynb
  09_reproduce_tables.ipynb
results/            JSON written by runs, and the tables and figures that notebook 08 builds from them (tables/, figures/)
tests/              CPU smoke tests
```

Notebooks stay thin: clone the repository, install it, call into `src/`. The same notebook has to run on Colab and on Kaggle, so paths are resolved in one helper.

`09_reproduce_tables.ipynb` matters most for grading. It downloads the released weights and rebuilds the tables and figures on a fresh Colab T4 in well under an hour.

## Working rules

- The development laptop runs Windows 11 (Ryzen 7 5800H, 32 GB RAM, AMD RX 6600M without CUDA). Anything run locally is a CPU smoke test on a tiny subset: one epoch, a handful of images. Training and all measurements run on Kaggle and Colab, started by the author.
- Code runs on Windows for those smoke tests and on Linux in Colab and Kaggle. Use `pathlib`, keep shell commands out of the Python code, and do not assume a Linux path anywhere.
- Never invent or estimate a result. A number enters the README, a table or a figure only from a file under `results/`.
- The repository is public. No secrets, no personal data, no course PDFs. The Roboflow key is read from an environment variable or the notebook's secret store.
- Weights and datasets are not committed. Weights go to a GitHub release, datasets are rebuilt by the data script.
- Ultralytics is AGPL-3.0. License this repository AGPL-3.0 to stay compatible.
- Code, comments, README and notebooks are in English. Write README, notebook text and docstrings in plain, direct sentences: no em dashes, no filler openings, no marketing words, no emoji.
- The author presents the code in the video and writes the Methodology section from it, so he has to understand every part. Prefer readable code over clever code. When a module is done, explain in the chat in a few plain sentences what it does, why it is built that way, and which equation in the paper it corresponds to.
- The paper needs a data availability statement and a declaration of generative AI use. Record each dataset's source URL, version and stated license in `DATA.md`. The AI-use declaration will be written from the git history. Changed on 14 Dec 2026: GitHub shows a `Co-Authored-By` line as a second author with a picture, so new commits do not carry it. They end with the line `Assisted-by: Claude Code (<model name>)`, without an e-mail address, which GitHub shows as plain text only. The messages of the six earlier commits were rewritten to this form on the same day. No file changed, but every commit id did. Result files written before that record the old ids, and `results/README.md` lists the old and the new id of each commit.
- Keep every stage restartable. Kaggle sessions end after 9 to 12 hours and Colab sessions can end at any time, so save checkpoints to persistent storage and support resume.
- Add a dependency only when a stage needs it, and say why in the commit message.

## First tasks, in order

1. Repository skeleton as in the layout: installable package, `requirements.txt`, `.gitignore` for datasets, runs, weights and `docs/`, `.gitattributes`, `LICENSE`, README and `DATA.md` stubs.
2. `notebooks/00_env_check.ipynb`. Print the Python, torch, ultralytics, onnxruntime and TensorRT versions, the GPU and CPU names and the RAM. Confirm that `distill_model` and `quantize=8` exist in the installed ultralytics with one short run each on `coco8.yaml`. Time 100 training iterations of YOLO26s and YOLO26m on VisDrone at 640 and 960 to estimate the epoch time. Write `results/env/<platform>.json`.
3. Read the Mission 1 section of the technical specification and write a one-page summary of the class definitions and state rules to `docs/mission1_rules.md` (this file may be committed; it is our summary, not the PDF).
4. `notebooks/01_dataset_build.ipynb` and `edgedet.data`. VisDrone through `VisDrone.yaml`, the Roboflow download with the key from the secret store, a provisional 4-class merge following `docs/mission1_rules.md`, statistics and sample grids saved under `results/data/`.
5. `edgedet.bench`, verified on the stock `yolo26n.pt`.
6. Pruning feasibility on CPU. Trace YOLO26s with Torch-Pruning, remove 20 % of the channels with the attention block and the prediction layers excluded, confirm a forward pass and the new FLOPs, and write down what had to be rewritten. Stop after a day and a half and switch to the fallback if it still fails.

After task 4 the author runs notebooks 00 and 01 on Colab or Kaggle and takes the environment JSON, the timing numbers, the class statistics, the sample grids and `docs/mission1_rules.md` back to the planning chat. The class mapping, the resolution and the model pair are fixed there.

## Related work found during the tooling check

To be cited in the paper's Related Work. The full literature notes are in the Claude project.

- Structured pruning with channel-wise distillation on YOLOv8 for aerial detection: [Sabaghian 2025](https://doi.org/10.48550/arXiv.2509.12918) (not read in full).
- Structured pruning and QAT on YOLO11n and YOLO12n for aerial weed detection, with TensorRT on a Jetson Orin Nano: [Khater 2025](https://doi.org/10.48550/arXiv.2509.18193) (not read in full).
- YOLO26 and other lightweight detectors on an edge-AI camera for UAV-oriented monitoring: [Lee 2026](https://doi.org/10.3390/w18162029) (not read in full).

None of these chains all four techniques on one detector.
