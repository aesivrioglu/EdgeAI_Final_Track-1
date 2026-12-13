# Datasets

No dataset is stored in this repository. The notebooks download each one from its source.

## VisDrone2019-DET

- Used for: Vehicle and Human.
- Source: https://github.com/VisDrone/VisDrone-Dataset, downloaded through the `VisDrone.yaml` file of Ultralytics.
- Size: 6,471 training, 548 validation and 1,610 test-dev images. The counts are from https://docs.ultralytics.com/datasets/detect/visdrone.
- Classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.
- License, checked on 13 Dec 2026: the GitHub repository states none. The data protection page of the VisDrone team (http://aiskyeye.com/data-protection/) states Creative Commons Attribution-NonCommercial-ShareAlike 3.0 and academic use only. That page names VisDrone2021. We follow these terms for the 2019 images as well.

## UAP and UAI landing areas

- Used for: UAP and UAI.
- Source: https://universe.roboflow.com/teknofest-2023/uap-uai-alanlari-veri-seti
- Classes: UAP, UAP-, UAİ, UAİ-, car, people.
- License: CC BY 4.0, as noted on 7 Dec 2026.
- Version and image count: to be filled in by `01_dataset_build`.

## COCO

- Used for: the pretrained YOLO26 weights, and coco8 (eight images) in the smoke tests.
- Source: https://cocodataset.org, through Ultralytics.
