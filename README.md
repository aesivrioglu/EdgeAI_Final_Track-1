# Compressing a YOLO26 aerial object detector

Final project for ECE 568, Optimization for Edge AI, at Abdullah Gül University.

The project takes the object detection task of the TEKNOFEST 2026 Artificial Intelligence in Aviation competition (Mission 1) and asks how much accuracy a YOLO26 detector keeps after four compression steps in a row:

1. knowledge distillation,
2. structured channel pruning,
3. SVD low-rank factorization,
4. LSQ quantization-aware training at 8 and 4 bits.

It also asks whether the compressed larger model is better than a smaller model trained directly. The detector has four classes: vehicle, human, flying car park (UAP) and flying ambulance landing area (UAI). The rules we follow are in [docs/mission1_rules.md](docs/mission1_rules.md).

## Status

The dataset is built and four models are trained on Kaggle: YOLO26m, YOLO26s and YOLO26n without compression, and YOLO26s with the trained YOLO26m as its teacher. The distilled YOLO26s is pruned in six steps to 60 % of its channels, with a fine-tuning after every step. The model with 20 % of its channels removed is factorized at three energy thresholds and fine-tuned. The factorized model with the threshold 0.80 is trained with LSQ quantizers at W8A8, W4A8 and W4A4, each at two learning rates, and the directly trained YOLO26n at W8A8. A control run trains the 20 % pruning stage again without the teacher. Notebook 07 measured the size, the latency, the GPU memory and the energy of every model on a Colab T4, and before that in one Kaggle session with a T4, which also measured the accuracy of every model and the confidence intervals of the test accuracy. All training runs are finished. The result files are under `results/`, and [results/README.md](results/README.md) says what each file holds. The tables and figures built from them are in [results/tables/tables.md](results/tables/tables.md) and `results/figures/`.

Every number in the tables and in the figures comes from a file under `results/`.

## Where to start

1. To see the results without running anything, open [results/tables/tables.md](results/tables/tables.md) and the figures in [results/figures](results/figures). Notebooks 08 and 09 are stored with the outputs of a run on Kaggle, so GitHub shows what they print.
2. To check the results, open [notebook 09 in Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/09_reproduce_tables.ipynb), choose the T4 GPU and run all cells. It downloads the trained weights, measures accuracy and latency again and puts the new values next to the stored ones. It needs no account besides Google and no training. Without a Roboflow key it took 24 minutes on a Colab T4.
3. To build the tables and figures alone, run notebook 08. It needs no GPU.

Notebooks 01 to 07 are the steps that produced the results, in their order. The training runs of notebooks 02 to 06 took 37.1 hours in total on two T4 GPUs, so they are not meant to be run from the first to the last. Each of them can be started on its own: weights of an earlier step that the session does not have are downloaded from the release. Notebooks 01 to 06 and the accuracy part of notebook 07 need a free Roboflow key for the landing-area images, stored as the notebook secret `ROBOFLOW_API_KEY`.

## Run the notebooks

| Notebook | What it does | Open |
|---|---|---|
| `00_env_check` | Tests the Ultralytics features we need and measures the training time per epoch | [Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/00_env_check.ipynb), [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/00_env_check.ipynb) |
| `01_dataset_build` | Builds the four-class dataset and its statistics. Needs a free Roboflow key, no GPU | [Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/01_dataset_build.ipynb), [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/01_dataset_build.ipynb) |
| `02_baselines` | Trains YOLO26m, YOLO26s and YOLO26n without compression | [Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/02_baselines.ipynb), [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/02_baselines.ipynb) |
| `03_distillation` | Trains YOLO26s again with the trained YOLO26m as its teacher | [Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/03_distillation.ipynb), [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/03_distillation.ipynb) |
| `04_pruning` | Removes channels from the distilled YOLO26s in steps of 10 %, with a fine-tuning after every step | [Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/04_pruning.ipynb), [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/04_pruning.ipynb) |
| `05_svd` | Writes convolutions of the pruned model as two smaller ones with a truncated SVD and fine-tunes each variant | [Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/05_svd.ipynb), [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/05_svd.ipynb) |
| `06_lsq_qat` | Quantizes the factorized model to 8 and 4 bits with learned step sizes (LSQ) and fine-tunes each variant | [Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/06_lsq_qat.ipynb), [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/06_lsq_qat.ipynb) |
| `07_benchmark_t4` | Measures size, latency, throughput, GPU memory, energy and accuracy of every model in PyTorch, TensorRT and ONNX Runtime | [Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/07_benchmark_t4.ipynb), [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/07_benchmark_t4.ipynb) |
| `08_figures` | Builds the tables and figures of the paper from the result files. Measures nothing, needs no GPU | [Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/08_figures.ipynb), [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/08_figures.ipynb) |
| `09_reproduce_tables` | Checks the results on a fresh machine: builds the tables, measures the accuracy and the latency of the main models again from the released weights, and shows the two state outputs | [Colab](https://colab.research.google.com/github/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/09_reproduce_tables.ipynb), [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/aesivrioglu/EdgeAI_Final_Track-1/blob/main/notebooks/09_reproduce_tables.ipynb) |

Each notebook clones this repository and installs it. Choose a T4 GPU first, unless the table says that none is needed. On Kaggle, also switch Internet on.

Long training runs use Kaggle. The tables and figures take the sizes, latencies, GPU memory and energy from the benchmark on a Colab T4 (`results/bench/colab.json`). The same benchmark from a Kaggle session is kept beside it (`results/bench/kaggle.json`).

The trained weights of all models are in the release [weights-v1](https://github.com/aesivrioglu/EdgeAI_Final_Track-1/releases/tag/weights-v1). Notebooks 03 to 07 and 09 download from there what the session does not have. The same files, with a model card, are on Hugging Face as [ErenSivrioglu/yolo26-aerial-compression](https://huggingface.co/ErenSivrioglu/yolo26-aerial-compression).

## Layout

```
configs/        dataset and experiment files
docs/           rules of the detection task
notebooks/      Colab and Kaggle notebooks, they only call the package
results/        JSON files written by the runs, and the tables and figures built from them
src/edgedet/    the Python package
tests/          CPU smoke tests
```

## Local smoke tests

The tests run on a CPU and train a few batches on coco8, a dataset of eight images. Python 3.11 or newer is needed.

```
python -m venv .venv
.venv/Scripts/activate        # on Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .[test]
pytest
```

`pytest -m "not training"` skips the training runs and finishes in seconds.

## Data and license

Dataset sources, versions and licenses are listed in [DATA.md](DATA.md). Datasets and weights are not stored in this repository. The weights are in the release and on Hugging Face, both named above.

The code is licensed under AGPL-3.0, the license of Ultralytics, which it builds on.
