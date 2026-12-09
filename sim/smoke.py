"""Phase-1 smoke test: kitless Isaac Lab env with cameras on Newton physics + Newton Warp renderer.

    .venv/bin/python -m sim.smoke --task IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor --num_envs 4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="SkillForge-Tabletop-v0")
    p.add_argument("--num_envs", type=int, default=4)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--physics", default="", help="preset selector, e.g. newton_mjwarp (only for tasks with presets)")
    p.add_argument("--renderer", default="newton_renderer")
    p.add_argument("--out", default="runs/smoke")
    args = p.parse_args()

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401  (registers tasks)
    import isaaclab_tasks.contrib  # noqa: F401
    import sim.tabletop  # noqa: F401  (registers SkillForge-Tabletop-v0)
    from isaaclab.app.sim_launcher import launch_simulation
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs, overrides=[f"physics={args.physics}"] if args.physics else [])
    if args.renderer == "newton_renderer":
        from isaaclab.sensors import CameraCfg
        from isaaclab_newton.renderers.newton_warp_renderer_cfg import NewtonWarpRendererCfg

        for name, sub in vars(cfg.scene).items():
            if isinstance(sub, CameraCfg):
                sub.renderer_cfg = NewtonWarpRendererCfg()
                print(f"camera {name}: renderer -> newton_warp")

    with launch_simulation(cfg, {"headless": True, **({"physics": args.physics} if args.physics else {})}):
        import numpy as np
        import torch
        from PIL import Image

        env = gym.make(args.task, cfg=cfg)
        obs, _ = env.reset(seed=0)
        print("obs groups:", {k: {kk: tuple(v.shape) for kk, v in g.items()} if isinstance(g, dict) else tuple(g.shape)
                              for k, g in obs.items()})
        print("action space:", env.action_space.shape)
        robot = env.unwrapped.scene["robot"]
        print("robot bodies:", robot.body_names)
        try:
            from pxr import Usd  # noqa: F401
            stage = env.unwrapped.sim.stage
            hands = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == "panda_hand" and "env_0/" in str(p.GetPath())]
            print("panda_hand prims:", hands)
        except Exception as e:  # noqa: BLE001
            print("stage traverse failed:", e)
        # Absolute IK target: fingertip pose in the robot base frame, quaternion (x, y, z, w);
        # (1, 0, 0, 0) = 180 deg about x, i.e. gripper pointing down. Last entry: gripper (+1 open).
        n = env.unwrapped.num_envs
        dev = env.unwrapped.device
        act = torch.tensor([0.5, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0], device=dev).repeat(n, 1)
        t0 = time.time()
        for i in range(args.steps):
            if i == args.steps // 2:
                red = obs["privileged"]["cube_red"]
                act[:, 0:2] = red[:, 0:2]
                act[:, 2] = 0.15
            obs, rew, term, trunc, info = env.step(act)
        ee = obs["policy"]["ee_pose"][0].tolist()
        print("ee pose env0 (hand frame):", [round(v, 3) for v in ee])
        print("red cube env0:", [round(v, 3) for v in obs["privileged"]["cube_red"][0].tolist()])
        dt = time.time() - t0
        print(f"{args.steps} steps x {args.num_envs} envs in {dt:.2f}s -> {args.steps * args.num_envs / dt:.0f} env-steps/s")
        import subprocess
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
        print(f"GPU memory (whole device): {used}")

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        saved = 0
        for gname, g in obs.items():
            if not isinstance(g, dict):
                continue
            for k, v in g.items():
                if v.ndim == 4 and v.shape[-1] in (3, 4):
                    img = v[0, ..., :3].detach().float().cpu().numpy()
                    if img.max() <= 1.0:
                        img = img * 255
                    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(out / f"{gname}_{k}.png")
                    print(f"saved {gname}/{k}: shape {tuple(v.shape)} mean {img.mean():.1f} std {img.std():.1f}")
                    saved += 1
        print("images saved:", saved)
        env.close()


if __name__ == "__main__":
    main()
