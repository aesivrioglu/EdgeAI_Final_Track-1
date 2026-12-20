# Result files

Each run writes JSON files into this folder. A file records the configuration, the package versions, the hardware, the seed and the git commit of the code that produced it. The tables and figures are built from these files only.

## Files

| File | Written by | Content |
|---|---|---|
| `env/kaggle.json` | notebook 00 | package versions, hardware, the checks of the Ultralytics features and the measured training time |
| `data/dataset.json` | notebook 01 | images, boxes per class and box sizes for each split of the four-class dataset |
| `data/class_counts.png`, `data/box_sizes.png` | notebook 01 | plots of the class counts and of the box sizes |
| `train/<run>.json` | notebooks 02 to 06 | options, sessions, training hours and the curve of one training run |
| `baselines/kaggle_val.json`, `baselines/kaggle_test.json` | notebook 02 | accuracy of YOLO26m, YOLO26s and YOLO26n on the validation and on the test split |
| `kd/kaggle_val.json`, `kd/kaggle_test.json` | notebook 03 | accuracy of YOLO26s trained with the YOLO26m teacher, on both splits |
| `prune/kaggle_steps.json` | notebook 04 | for each pruning step: parameters and GFLOPs before and after the step, and the accuracy right after the removal, with new batch-normalization statistics and before any training |
| `prune/kaggle_val.json`, `prune/kaggle_test.json` | notebook 04 | accuracy after the fine-tuning: all six steps (10 to 60 %) on the validation split, the three reported levels (20, 40 and 60 %) on the test split, and the control run `yolo26s_p20_noteacher` on both |
| `svd/kaggle_variants.json` | notebook 05 | for each energy threshold: parameters and GFLOPs before and after the factorization, the rank of every layer, and the accuracy right after the factorization, with new batch-normalization statistics and before any training |
| `svd/kaggle_val.json`, `svd/kaggle_test.json` | notebook 05 | accuracy of the three factorized variants after the fine-tuning, on both splits |
| `quant/kaggle_variants.json` | notebook 06 | for each quantized variant: the bit widths of every layer, the number of weights at each bit width, and the accuracy right after the quantizers were put in, with new batch-normalization statistics and before any training |
| `quant/kaggle_val.json`, `quant/kaggle_test.json` | notebook 06 | accuracy of the quantized variants after the fine-tuning, on both splits, computed by PyTorch with the quantizers in the model |
| `bench/colab.json` | notebook 07 | the same as `bench/kaggle.json`, measured on a Colab T4. The tables and figures use this file |
| `bench/kaggle.json` | notebook 07 | for each model: parameters, GFLOPs and storage as trained and as deployed, and for each runtime the latency (median, p95), the throughput, the GPU memory, the power and the energy per image. The file starts with the machine and the settings of the measurement |
| `bench/kaggle_val.json`, `bench/kaggle_test.json` | notebook 07 | accuracy of all 18 models on both splits, measured in the session of the benchmark |
| `bench/colab_printed_accuracy.txt` | notebook 07 | the accuracy that the Colab session printed, three decimals. Its JSON files were lost when Colab disconnected the runtime |
| `bench/intervals.json` | notebook 07 | for ten models, both heads, all test images and each source: the mAP@0.5 of the test split and its value in each of 1,000 resamples of the test images. The confidence intervals of the differences between two models are computed from it |
| `reproduce/colab.json`, `reproduce/colab_test.json` | notebook 09 | the run of notebook 09 on a Colab T4: the latency of three models and the test accuracy of the eight models of the main table, measured again from the released weights. A check, not a source of the tables |
| `reproduce/kaggle.json`, `reproduce/kaggle_test.json` | notebook 09 | the same from a Kaggle session without a Roboflow key, so the accuracy is that of the VisDrone images. The saved outputs of the notebook are from this session |
| `tables/<name>.tex`, `tables/<name>.csv`, `tables/tables.md` | notebook 08 | the tables of the paper, built from the JSON files of this folder: each one as a LaTeX table and as CSV, and all of them in one Markdown file |
| `figures/<name>.png`, `figures/<name>.pdf` | notebook 08 | the figures of the paper, built from the same files |

The accuracy files hold both detection heads (`with_nms` and `one_to_one`) and three image sets: all images of the split, the VisDrone part and the landing-area part.

Nothing is chosen from the test split. The number of epochs and the weights of each run (`best.pt`) are chosen on the validation split.

The test files were written on 15 Dec 2026 by the script versions of notebooks 02 and 03 with the finished training runs attached, at commit `349a3af`. A finished run is not trained again. These sessions measured the validation split again as well, and every value was equal to the file written after the training.

The pruning chain ran on 15 Dec 2026 in one Kaggle session at commit `0b273b2`: six steps and 78 epochs in 6.0 training hours. The runs `yolo26s_p10` to `yolo26s_p60` each start from the pruned weights of the step before. The parameters and GFLOPs in `prune/kaggle_steps.json` are counted at 640 px on the unfused model with both detection heads.

The three factorized variants ran on 15 Dec 2026 in one Kaggle session at commit `825000a`. Each starts from `yolo26s_p20` and was fine-tuned for 12 epochs, about one hour each. The variant with the threshold 0.90 changes 11 of 108 layers and 4 % of the GFLOPs, so it mostly shows what 12 more epochs do to the pruned model.

The training runs were started on Kaggle as script versions of notebooks 02 to 05 with the same code cells. `baselines/kaggle_val.json` joins the files of two Kaggle sessions. One session trained YOLO26m, the other trained YOLO26s and YOLO26n. No value was changed.

The three quantized variants ran on 16 Dec 2026 at commit `c64f579`, on a second Kaggle account of the author, because the project account had used its weekly GPU quota. Two sessions ran at the same time: one trained W8A8, the other W4A8 and then W4A4. Each starts from `yolo26s_p20_svd80` and was fine-tuned for 12 epochs, 1.6 to 1.7 hours each. The start weights and the teacher came from a private dataset of that account, copied unchanged from the outputs of notebooks 04 and 05. The three `quant/` files join the files of the two sessions, which hold different variant names. No value was changed.

Two more W8A8 runs followed on 16 Dec 2026 on the same account, each in a session of its own, 12 epochs each. `yolo26s_p20_svd80_w8a8_lowlr` repeats the W8A8 variant with `lr0` 0.001 in place of 0.01 and nothing else changed (commit `917823c`, 1.6 hours). `yolo26n_w8a8_lowlr` quantizes the directly trained YOLO26n with the same settings, the YOLO26m teacher included (commit `d29ce50`, 1.1 hours). The first W8A8 run stays in the files as the run with the recipe of the other stages. The `quant/` files now join four sessions by variant name. No value was changed.

The benchmark ran on 16 Dec 2026 in one Kaggle session at commit `e78cde6`, on the second Kaggle account of the author, with the weights of all runs from a private dataset of that account. The machine had two T4 GPUs, of which the benchmark uses one, and a Xeon CPU at 2.0 GHz with four logical cores. The settings: 960 px, batch 1, the one-to-one head, TensorRT 11.5 with FP16 engines for the unquantized models and INT8 engines from the Q/DQ graph for the 8-bit models, ONNX Runtime 1.32 with two threads. Each measurement ran in a process of its own. Thirteen models have latencies. The two 4-bit variants have sizes and accuracy only, because no runtime that we measure executes 4-bit codes, and the pruning steps at 10, 30 and 50 % have accuracy only. All 18 models were validated again on both splits. Every value that a stage had already written came out the same to four decimals, and the three pruning steps got their first values on the test split.

The benchmark ran again on 17 Dec 2026 on Google Colab, at commit `3f92d35`: one T4 GPU, a Xeon CPU at 2.0 GHz with two logical cores, torch 2.14.1, TensorRT 11.5, ONNX Runtime 1.32 with two threads, the same settings as on Kaggle. The weights were downloaded from the release `weights-v1`. `bench/colab.json` was read out of the file viewer of Colab and written here again. Its SHA-256 is equal to that of the file in the Colab session (`a0a4093d...03a8`). The sizes are equal to those of the Kaggle file. The accuracy part of that session ran through, but Colab disconnected the runtime for inactivity afterwards, and its accuracy files were lost. What the cell printed is kept in `bench/colab_printed_accuracy.txt`. The unquantized models are equal to the Kaggle files in every printed value. The quantized models differ by at most 0.003 in mAP@0.5 over all images. The tables take the accuracy from the Kaggle files.

`bench/intervals.json` was measured on 17 Dec 2026 in a Kaggle session of its own on the second account, at commit `3f92d35`, with the weights from the release. The file of the session has one number on each line. It was written again with every list on one line, which changes no value.

The two 4-bit variants were trained again on 17 Dec 2026 with `lr0` 0.001 (`yolo26s_p20_svd80_w4a8_lowlr`, `yolo26s_p20_svd80_w4a4_lowlr`), in one Kaggle session on the second account at commit `e7d2142`, 12 epochs each. The `quant/` files now join five sessions by variant name. No value was changed.

Notebook 09 ran on Google Colab on 18 Dec 2026, at commit `0e24220`, with the weights from the release. It ran twice in one session. The first time the session had no Roboflow key, as a grader would have it: the notebook built the VisDrone part of the test split only, measured the accuracy there and the latency, and showed the synthetic flight, in 24 minutes. Then the key was given to the notebook, and the cells from the dataset on ran again: the whole test split was built, the accuracy was measured over all images, the measured latencies were kept, and the frames of the landing video were shown. The two files of `reproduce/` were read out of the file viewer of Colab and written here again, with the SHA-256 of the files in the session. Against `bench/kaggle_test.json` the six unquantized models differ by at most 0.00001 in any value, the two 8-bit models by at most 0.002. The TensorRT latencies are within 5 % of `bench/colab.json`, the CPU latencies 12 to 14 % lower.

Notebooks 08 and 09 ran on Kaggle on 20 Dec 2026, one after the other in one session at commit `6f4506d`, and are stored in `notebooks/` with their outputs. The session had no Roboflow key. No cell failed, and notebook 09 took 23 minutes. Of every progress bar only the last state was kept, nothing else was taken out of the outputs. `reproduce/kaggle.json` and `reproduce/kaggle_test.json` are the files that notebook 09 wrote. All 128 accuracy values on the VisDrone images are equal to `bench/kaggle_test.json`, also those of the 8-bit models. The TensorRT latencies are within 4 % of `bench/colab.json`. The CPU latencies are 42 to 53 % below that file and within 8 % of `bench/kaggle.json`.

The control run `yolo26s_p20_noteacher` ran on 17 Dec 2026 on the second Kaggle account, in a session of its own at commit `e7d2142`: 20 epochs in 1.0 hours. It trains the 20 % pruning stage a second time without the teacher. Its start weights are `start.pt` of `yolo26s_p20`, copied unchanged from the output of the pruning session into a private dataset of that account, so the two runs start from the same pruned model. Its entries were added to the two `prune/` accuracy files by name. No value was changed.

The tables and figures were built on 17 Dec 2026 by notebook 08 on a laptop. It measures nothing and only reads the files above. Where the benchmark has measured a model, the tables take its accuracy from the benchmark files.

The training runs and the accuracy values are from Kaggle with two T4 GPUs. The sizes, latencies, GPU memory and energy in the tables are from the Colab session. `bench_platforms` in `configs/report.yaml` names the benchmark that is used first.

## Commit ids recorded before 14 Dec 2026

On 14 Dec 2026 the commit messages of this repository were rewritten. No file changed, but every commit got a new id. Result files written before that date record the old id. The table gives the commit with the same content in the current history.

| Recorded id | Id in the current history | Commit |
|---|---|---|
| `5f1715d5c6346c9255467b8a169d6ae2c0e6359e` | `d0e4fa8c43efa6ec2096cc4fb391e0e12d412418` | Add repository skeleton, Mission 1 rules and environment check |
| `9a3f4b3c03e665434b0d18f9e906de298455bac6` | `c95ca4211aa24e4d11a5e5abe19b6f1353145a50` | Add the four-class dataset build |
| `e7bc45a87f1ec96117caa323f6a72807b400e08f` | `08fad24389ba69d9788c8c3ec496513266cb84ec` | Add resumable training and the baseline notebook |
| `6ab9ad5e24680cd22b053e269e0e98357caa015a` | `4892eb8308e3aa0278833ab3aaf81a6f509744fa` | Fix the detection limit for all accuracy measurements |
| `3b3f576a3a07926386bb0e395a45e5e7d2a031f2` | `fc4333da1ae85fb2d7e446edb0f9f9464ec3e95b` | Train 60 epochs at 960 px and add the Kaggle environment record |
| `d9ff2a5f067abe83ab15dde3166613734c247490` | `65428fa1779c1824c04cf108e5e3661215b90af4` | Add knowledge distillation and notebook 03 |
| `ae558ffa0fa943c01a3a8766a5bae8cd4394acd1` | `390848357598fc39bbd1f01e0e11bc9bb3e0f9d7` | Add channel pruning with Torch-Pruning |

The environment record `env/kaggle.json` was written with `6ab9ad5`, the three baseline runs with `3b3f576` and the distillation run with `d9ff2a5`.
