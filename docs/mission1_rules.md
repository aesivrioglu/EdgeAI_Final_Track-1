# Mission 1 rules used in this project

Summary of the TEKNOFEST 2026 Artificial Intelligence in Aviation technical specification, version 1.1 (20 Apr 2026). Page numbers refer to that document. This file is our own summary. The PDF is linked in `CLAUDE.md` and is not part of the repository.

We do not enter the competition. We take the problem definition from the specification: the classes, the state labels and the metric. Teams, reports, sessions, the server protocol, Mission 2 and Mission 3 are out of scope.

## Classes (Tables 2 and 4, p. 10 and 14)

| ID | Class | What counts | Motion state | Landing state |
|---|---|---|---|---|
| 0 | Vehicle | Motor road vehicles (cars, motorcycles, buses, trucks, tractors, ATVs), rail vehicles (trains, locomotives, wagons, trams, monorails, funiculars) and all sea vehicles | 0 or 1 | -1 |
| 1 | Human | Every person, standing or sitting | -1 | -1 |
| 2 | UAP, flying car park | Light blue disc, 4.5 m across, marked "UAP" | -1 | 0 or 1 |
| 3 | UAI, flying ambulance landing area | Red disc, 4.5 m across, marked "UAİ" | -1 | 0 or 1 |

The disc drawings are from earlier years and the specification calls them representative (p. 13). Figure 9 shows a red disc with a white crescent in place of the text.

## Labelling rules

- Objects cut by the frame edge or partly hidden by another object still have to be detected (p. 10 and 11).
- A bicycle or motorcycle and its rider are one Vehicle box. The rider is not a Human (p. 11).
- A scooter without a rider is a Vehicle. A person riding a scooter is a Human (p. 11).
- Each locomotive and each wagon is a separate object (p. 10).
- People and vehicles standing on a landing area are also detected as their own objects (p. 15).

## State rules

- Motion: 1 if the vehicle itself moves, 0 if it does not. Image motion caused by the moving camera does not count (p. 11).
- Landing: 1 only if the whole disc is inside the frame and nothing is on it. Any object on the disc makes it 0, including objects that belong to no class, such as a coat (p. 13 to 15).
- An object beside the disc that looks as if it were on it because of the camera angle also makes the state 0 (p. 15, Figure 11).

## Metric (section 9.1, p. 28 to 31)

- Mean average precision at an IoU threshold of 0.5.
- One ground-truth object is matched once. Further boxes on the same object are false positives (Example 4).
- A correct box with a wrong motion or landing state lowers the AP of its class (p. 29, Example 5).

## Images and speed

- Downward camera at 70 to 90 degrees, Full HD or 4K, 7.5 frames per second, 2,250 frames per session (p. 7).
- Altitude changes during a flight. Scenes cover city, forest and sea at any time of day, in rain and snow, in RGB or thermal, with blur, dead pixels, frozen frames and lost frames (p. 7 and 8).
- Hardware that processes one frame per second is enough, and speed is not scored (section 7, p. 23).
- The specification names no device. The Raspberry Pi 5 comes from the course guideline (Track 1, item 6), so the paper must not cite the specification for it.

## What this means for our work

- The compression study reports plain detection mAP@0.5 on the four classes, because the four techniques act on the detector. The states are produced in `edgedet.post` from the boxes and the frames. Our data has no labels for the states, so their accuracy is not measured.
- VisDrone `pedestrian` and `people` map to Human, except for riders. VisDrone labels riders and their vehicles as separate boxes, so the conversion has to find and remove the rider boxes.
- VisDrone `bicycle` is not a motor vehicle, but the rider rule treats a bicycle and its rider as one Vehicle. Provisional choice: Vehicle.
- VisDrone has no trains and no ships, and many of its images are oblique and not at 70 to 90 degrees. Both are limitations to state in the paper.
