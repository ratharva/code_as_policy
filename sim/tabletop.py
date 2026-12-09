"""SkillForge tabletop scene: Franka + table + coloured cubes + head/wrist RGB cameras.

Kitless: Newton (MuJoCo-Warp) physics, Newton Warp ray-traced cameras. Absolute end-effector IK
for the arm, binary gripper. Observation groups:

    policy      head_rgb, wrist_rgb (uint8-like, unnormalised), ee_pose, gripper   <- what code policies see
    privileged  cube poses                                                         <- scripted experts only

Isaac Lab 3.0 uses (x, y, z, w) quaternions; ``sim.env`` converts to the (w, x, y, z) layout
used by ``skills`` and ``safety``.
"""

from __future__ import annotations

import gymnasium as gym
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    DifferentialInverseKinematicsActionCfg,
)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialBaseCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass, replace
from isaaclab_assets import FRANKA_PANDA_CFG
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.renderers.newton_warp_renderer_cfg import NewtonWarpRendererCfg
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg

IMG_W, IMG_H = 320, 240
CUBE = 0.045
TABLE_TOP_Z = 0.0
EE_BODY = "panda_hand"
EE_OFFSET = (0.0, 0.0, 0.107)  # fingertip centre below panda_hand
# The flat Franka USD nests every link under Robot/Geometry/.
HAND_PRIM = "{ENV_REGEX_NS}/Robot/Geometry/" + "/".join(f"panda_link{i}" for i in range(8)) + "/panda_hand"


def _cube(name: str, color, pos) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE, CUBE, CUBE),
            rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg()],
            mass_props=[sim_utils.MassCfg(mass=0.05)],
            collision_props=[sim_utils.UsdPhysicsCollisionCfg()],
            physics_material=RigidBodyMaterialBaseCfg(static_friction=1.2, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
    )


def _camera(prim_path, pos, rot_xyzw, update_pose=False, convention="world") -> CameraCfg:
    return CameraCfg(
        prim_path=prim_path,
        update_period=0.0,
        update_latest_camera_pose=update_pose,
        height=IMG_H,
        width=IMG_W,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.01, 3.0)),
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot_xyzw, convention=convention),
        renderer_cfg=NewtonWarpRendererCfg(),
    )


@configclass
class TabletopSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, -0.5)),
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 1.3, 1.0),
            collision_props=[sim_utils.UsdPhysicsCollisionCfg()],
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.45, 0.35)),
        ),
    )
    robot = replace(FRANKA_PANDA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    cube_red = _cube("CubeRed", (0.85, 0.1, 0.1), (0.5, -0.1, CUBE / 2))
    cube_green = _cube("CubeGreen", (0.1, 0.75, 0.15), (0.5, 0.12, CUBE / 2))
    # Head camera: across the table from the robot, facing it (yaw 180 deg) and tilted 40 deg down.
    # World convention: camera looks along +x with +z up; quaternion is (x, y, z, w).
    head_cam = _camera("{ENV_REGEX_NS}/HeadCam", (1.25, 0.0, 0.7), (-0.3420, 0.0, 0.9397, 0.0))
    # Wrist camera: on the hand, 7 cm off-axis, looking along the fingers (hand +z) tilted 15.6 deg inward.
    # ROS convention: camera looks along +z.
    wrist_cam = _camera(HAND_PRIM + "/WristCam", (0.07, 0.0, 0.05), (0.0, -0.1357, 0.0, 0.9907), update_pose=True, convention="ros")
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=2500.0),
    )


@configclass
class ActionsCfg:
    arm = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name=EE_BODY,
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=EE_OFFSET),
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": 0.1}
        ),
    )
    gripper = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_finger_joint1"],
        open_command_expr={"panda_finger_joint1": 0.04},
        close_command_expr={"panda_finger_joint1": 0.0},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        head_rgb = ObsTerm(func=mdp.image_rgb, params={"sensor_cfg": SceneEntityCfg("head_cam"), "normalize": False})
        wrist_rgb = ObsTerm(func=mdp.image_rgb, params={"sensor_cfg": SceneEntityCfg("wrist_cam"), "normalize": False})
        ee_pose = ObsTerm(func=mdp.body_pose_w, params={"asset_cfg": SceneEntityCfg("robot", body_names=EE_BODY)})
        joint_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class PrivilegedCfg(ObsGroup):
        cube_red = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("cube_red")})
        cube_red_quat = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("cube_red")})
        cube_green = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("cube_green")})
        cube_green_quat = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("cube_green")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_red = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.08, 0.08), "yaw": (-0.8, 0.8)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("cube_red"),
        },
    )
    reset_green = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.05, 0.08), "yaw": (-0.8, 0.8)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("cube_green"),
        },
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class RewardsCfg:
    pass


@configclass
class TabletopEnvCfg(ManagerBasedRLEnvCfg):
    scene: TabletopSceneCfg = TabletopSceneCfg(num_envs=4, env_spacing=2.5, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()

    def __post_init__(self):
        # 15 Hz policy rate (PCP), 120 Hz physics.
        self.decimation = 8
        self.episode_length_s = 20.0
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        self.sim.physics = NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=600, nconmax=120, cone="elliptic", integrator="implicitfast", impratio=10,
            ),
            num_substeps=2,
            use_cuda_graph=True,
        )
        self.scene.robot.spawn.variants["Physics"] = "mujoco"
        # IK targets need gravity compensation to hold still between commands.
        self.scene.robot.spawn.rigid_props = [MujocoRigidBodyCfg(gravcomp=1.0)]


TASK_ID = "SkillForge-Tabletop-v0"
if TASK_ID not in gym.registry:
    gym.register(
        id=TASK_ID,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": f"{__name__}:TabletopEnvCfg"},
        disable_env_checker=True,
    )
