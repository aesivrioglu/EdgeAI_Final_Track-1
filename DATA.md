# Datasets

No dataset is stored in this repository. The notebooks download each one from its source.

## VisDrone2019-DET

- Used for: Vehicle and Human.
- Source: https://github.com/VisDrone/VisDrone-Dataset, downloaded through the `VisDrone.yaml` file of Ultralytics.
- Size: 6,471 training, 548 validation and 1,610 test-dev images. The counts are from https://docs.ultralytics.com/datasets/detect/visdrone.
- Classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.
- License, checked on 13 Dec 2026: the GitHub repository states none. The data protection page of the VisDrone team (http://aiskyeye.com/data-protection/) states Creative Commons Attribution-NonCommercial-ShareAlike 3.0 and academic use only. That page names VisDrone2021. We follow these terms for the 2019 images as well.

## UAP and UAI landing areas

- Used for: UAP and UAI, and the vehicles and people around them.
- Source: https://universe.roboflow.com/deneme-sbiqr/uai-uap, version 2.
- Size: 3,802 frames in 1920 x 1080 and 3840 x 2160, without augmentation. The frames come from about 20 drone videos. Several file names refer to TEKNOFEST sample videos.
- Classes: bus, car, motorcycle, person, truck, uai, uap.
- License, checked on 13 Dec 2026: the export and the Roboflow API state CC BY 4.0. This is the statement of the uploader. Neither names the owner of the videos.
- Left out: one video that the set holds twice, with misplaced and swapped boxes in the second copy, and one frame with a wrong label. Each remaining video is limited to 200 frames.

Other sets that were looked at and not used:

- https://universe.roboflow.com/teknofest-2023/uap-uai-alanlari-veri-seti, version 1 (CC BY 4.0). Its 487 source frames show one stadium. They are stretched to 640 x 640, the training copies carry added noise, and the split is random over neighbouring frames. The chosen set holds frames of the same stadium in their original shape.
- Larger collections with the same classes. Many of their file names point to commercial stock footage, so the license stated by the uploader is doubtful.

## The combined dataset

`notebooks/01_dataset_build.ipynb` builds it from `configs/dataset.yaml`. The counts and box sizes are written to `results/data/dataset.json`.

- VisDrone keeps its official split: train, val and test-dev.
- The landing-area frames are split by place. No place appears in two splits. This was checked by matching SIFT features between the videos.
- Riders are joined with their vehicle, see `docs/mission1_rules.md`.

## COCO

- Used for: the pretrained YOLO26 weights, and coco8 (eight images) in the smoke tests.
- Source: https://cocodataset.org, through Ultralytics.
