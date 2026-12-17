#!/usr/bin/env python3
"""Batch synthesis of moving sound stimuli using the Wisconsin HRTF database.

Python port of ``wrapper_automation.m``: iterates over subjects, speeds,
angular resolutions and trajectories, calling
:func:`virtual_moving_sound_synthesis.synthesize` for each combination.

Author: Pradeep Dheerendra, Auditory Research Group,
Institute of Neuroscience, Newcastle University, NCL, UK
(C) 2015. Python port 2026. Released under the GNU GPL v3 (see LICENSE.txt).
"""

import os

from virtual_moving_sound_synthesis import HERE, synthesize

# path to the datasets
db_path = os.path.join(HERE, "dataset")

# path to the input file
inp_path = os.path.join(HERE, "input")

# path to the output files
output_path = os.path.join(HERE, "outputs_v7p8")

# prefix for the output file names
op_filename_prefix = "moving_sound_subj_"

# file to obtain the response
inp_file = "modulated_am_noise_80_fs48k.wav"

# subject numbers from 1 to 5
subj_no_list = [1, 2, 3, 4, 5]

# speeds in degrees per second
speed_list = [25, 50, 100]

# angular resolutions at which to move the sound source (degrees)
angular_res_list = [1, 10]

# auditory object trajectories
# note: make a closed loop to avoid sudden jumps
#   1: Left   to Center
#   2: Center to Right
#   3: Right  to Center
#   4: Center to Left
trajectory_list_cell = [[1, 4], [4, 1], [2, 3], [3, 2]]


def main():
    for subj_no in subj_no_list:
        # path to store the results for this subject
        out_path = os.path.join(output_path, str(subj_no))
        for speed in speed_list:
            for angular_res in angular_res_list:
                for trajectory_list in trajectory_list_cell:
                    synthesize(
                        db_path=db_path,
                        inp_path=inp_path,
                        out_path=out_path,
                        subj_no=subj_no,
                        speed=speed,
                        angular_res=angular_res,
                        trajectory_list=trajectory_list,
                        inp_file=inp_file,
                        op_filename_prefix=op_filename_prefix,
                    )


if __name__ == "__main__":
    main()
