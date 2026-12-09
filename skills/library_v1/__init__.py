"""skilllib - classical-CV skills for Franka cube tasks (head + wrist camera, 15 Hz).

Modules: geometry, perception, motion, grasp, place, stages, fitting.  See README.md and
registry.json.  Everything is parameterised by cube colour / targets / thresholds.
"""
from .geometry import (K, T_WORLD_CAM, TIP_OFFSET, CUBE_SIZE, CUBE_TOP_Z, CUBE_MID_Z,
                       pixel_to_world, world_to_pixel, quat_to_R, quat_yaw, yaw_from_quat,
                       tip_from_hand, hand_from_tip, wrap90, nearest_equivalent_yaw)
from .perception import (ColorSpec, RED, GREEN, COLORS, make_color, as_color, color_mask,
                         blob_mask, CubeDetection, top_face, pose_from_mask, silhouette_fit,
                         detect_cube, detect_cubes, detect_cube_exact, expected_pixel_area,
                         cube_visibility, cube_moved, wrist_blob, wrist_centering_error,
                         refine_xy_with_wrist)
from .motion import (make_row, hold_chunk, step_toward, rows_toward, step_yaw, CommandedPose,
                     reached, H_DEFAULT)
from .grasp import (GraspParams, GraspController, grasp_verdict, slip_detected, default_detector)
from .place import (PlaceTarget, place_tip_z, transport_tip_z, release_xy, release_yaw,
                    verify_placed)
from .stages import StageMachine, Task, PickPlaceParams, PickPlaceMachine
from .fitting import save_params, load_params, fit_grasp_offset

__all__ = [n for n in dir() if not n.startswith("_")]
