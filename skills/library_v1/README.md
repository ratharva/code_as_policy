# skilllib - composing cube-manipulation policies

Classical-CV skills for the Franka + head/wrist camera cube scene (15 Hz, action rows
`[x, y, z, qw, qx, qy, qz, g]`, tip = fingertip centre, base frame, metres, z up, table z = 0).
Everything takes colour / target / thresholds as arguments. `registry.json` lists every skill with
signature, summary and the source policy it came from. Copy the `skilllib/` folder next to your
`policy.py` and `from skilllib import ...`. Run tests: `python -m pytest -q skilllib/tests`.

| module | what |
|---|---|
| `geometry` | camera model, `pixel_to_world(uv, z)`, `world_to_pixel`, `quat_yaw`, `tip_from_hand`, `wrap90`, `nearest_equivalent_yaw` |
| `perception` | `detect_cube(img, color, top_z)` (HSV, top face = brightest-highest level, silhouette fallback), `detect_cube_exact` (flat-shade, fastest), `cube_visibility`/`expected_pixel_area` (occlusion), `wrist_blob` (optional) |
| `motion` | `rows_toward`, `hold_chunk`, `step_toward`, `CommandedPose` (rate-limited own command, yaw-rate limited) |
| `grasp` | `GraspController(color, GraspParams)` approach/descend/close/verify/lift + re-detect + retry; `grasp_verdict`, `slip_detected` |
| `place` | `PlaceTarget.on_cube(color) / .on_table(x, y) / .hold(z)`, `place_tip_z`, `release_xy/yaw`, `verify_placed` |
| `stages` | `PickPlaceMachine([Task(pick, place), ...])` full sequence machine with nudge / drop / miss / failed-stack recovery |
| `fitting` | `fit_grasp_offset(demos, color)`, `save_params`, `load_params` |
| `synth` | `render_head`, `MiniSim` kinematic mock for tests (no physics!) |

## Conventions
* Colour = `"red"`, `"green"` or `make_color(name, [(hue_lo, hue_hi)], s_min, v_min, top_rgb=None)`.
* Cube yaw in degrees, canonical `[-45, 45)` (90-degree symmetric); the gripper yaw is chosen with
  `nearest_equivalent_yaw(cube_yaw, current_yaw)` so the wrist rotates the least.
* Heights are tip heights: grasp 0.014, hover 0.12-0.13, release on a cube 0.060
  (`support_top_z + 0.014 + 0.001`).
* A cube whose top face is at height `h` must be detected with `top_z=h` (0.045 on table, 0.09 stacked).

## Recipes
Lift a cube of any colour (reactive, measured-pose controller):
```python
from skilllib import GraspController, GraspParams, load_params

class Policy:
    def __init__(self, params_dir):
        off = load_params(params_dir).get("off", [0, 0])
        self.ctl = GraspController("green", GraspParams(lift_z=0.25, xy_offset=tuple(off)))
    def reset(self): self.ctl.reset()
    def predict(self, obs): return self.ctl.predict(obs)      # (8, 8)
# fit.py:  off = fit_grasp_offset(demos, "green"); save_params(out_dir, {"off": list(off)})
```
Stack red on green, then blue on red (longer sequence), then park a cube on the table:
```python
from skilllib import PickPlaceMachine, Task, PlaceTarget, make_color
BLUE = make_color("blue", [(100, 130)])
tasks = [Task("red", PlaceTarget.on_cube("green")),
         Task(BLUE, PlaceTarget.on_cube("red", support_top_z=0.09)),
         Task("green", PlaceTarget.on_table(0.45, -0.10))]   # NB: green is now under red: pick order matters
class Policy:
    def __init__(self, params_dir=None): self.m = PickPlaceMachine(tasks)
    def reset(self): self.m.reset()
    def predict(self, obs): return self.m.predict(obs)        # (4, 8)
```
Custom flow from parts (what `PickPlaceMachine` does internally): `detect_cube` -> `CommandedPose.chunk`
toward hover -> descend -> close (`grasp_verdict` after ~10 calls) -> lift -> `release_xy`/`release_yaw`
-> lower to `place_tip_z` -> open -> retreat -> `verify_placed`; on `slip_detected` raise the arm
(so it stops occluding the table), re-detect, retry.

## Known gaps
* Single head view, fixed lighting/calibration (exact shades `RED.top_rgb`, `GREEN.top_rgb`; other colours
  need `make_color` HSV ranges, and a `top_rgb` for `detect_cube_exact`).
* Wrist camera helpers are uncalibrated pixel-space utilities, never used in a validated policy.
* Not covered: tilted/rolled cubes, cubes outside the workspace, more than two stack levels untested
  in the simulator, placing near other cubes (no collision avoidance), `PlaceTarget.hold` mid-sequence.
* `GraspController` (lift) and `PickPlaceMachine` (stack) are two proven controllers with different styles
  (measured-tip vs own commanded pose); only the first has been validated for pure lifting in the simulator.
