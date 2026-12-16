"""Vehicle motion state and landing-area suitability.

The detector gives boxes and classes. The specification also asks for two
states (docs/mission1_rules.md): whether a vehicle moves, and whether a landing
area is free. Both are computed here from the boxes and the frames, without a
second network. This part is outside the compression study.

geometry.py  box helpers shared by the other files.
landing.py   landing state of the UAP and UAI boxes of one frame.
camera.py    motion of the camera between two frames, as a homography.
motion.py    vehicle tracks over the frames and their motion state.
frames.py    both states for a sequence of frames, and the result format of the specification.
"""

# Class IDs of the specification (Tables 2 and 4), as in configs/dataset.yaml.
VEHICLE, HUMAN, UAP, UAI = 0, 1, 2, 3

# Values of the two states (Tables 3 and 5). NO_STATE marks a class that does not have the state.
STATIONARY, MOVING = 0, 1
UNSUITABLE, SUITABLE = 0, 1
NO_STATE = -1
