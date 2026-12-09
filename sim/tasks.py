"""Task definitions: success checks over privileged state (used by experts, eval and repair).

All checks take the numpy obs dict from ``sim.env.TabletopSim`` and return a bool array (num_envs,).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

CUBE = 0.045
REST_Z = CUBE / 2


@dataclass(frozen=True)
class Task:
    name: str
    instruction: str
    success: Callable[[dict], np.ndarray]
    max_steps: int  # policy steps at 15 Hz
    obj: str = "red"     # the cube the robot picks (perturbations act on it)
    other: str = "green"  # the other cube
    init: Callable | None = None  # init(sim, obs, seed) -> obs: a non-default start state


BESIDE_OFFSET = np.array([0.0, 0.08])  # place_red_beside_green: target = green xy + this (the robot's left)


def _lifted_fn(obj):
    def f(obs) -> np.ndarray:
        p = obs["priv"][f"cube_{obj}_pos"]
        return (p[:, 2] > REST_Z + 0.08) & (obs["gripper"] < 0.9)
    return f


def _stacked_fn(top, bottom):
    def f(obs) -> np.ndarray:
        a, b = obs["priv"][f"cube_{top}_pos"], obs["priv"][f"cube_{bottom}_pos"]
        xy = np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
        dz = a[:, 2] - b[:, 2]
        released = obs["gripper"] > 0.5
        return (xy < 0.02) & (np.abs(dz - CUBE) < 0.01) & (b[:, 2] < REST_Z + 0.01) & released
    return f


def _beside(obs) -> np.ndarray:
    red, green = obs["priv"]["cube_red_pos"], obs["priv"]["cube_green_pos"]
    err = np.linalg.norm(red[:, :2] - (green[:, :2] + BESIDE_OFFSET), axis=1)
    released = obs["gripper"] > 0.5
    return (err < 0.02) & (red[:, 2] < REST_Z + 0.01) & (green[:, 2] < REST_Z + 0.01) & released


def _yaw_quat(psi):
    return np.array([np.cos(psi / 2), 0.0, 0.0, np.sin(psi / 2)])


def _init_red_on_green(sim, obs, seed):
    """Start state for invert_stack: the red cube rests on the green one, turned up to 0.3 rad from it."""
    from sim.perturb import _yaw

    rng = np.random.default_rng([int(seed or 0), 11])
    g, gq = obs["priv"]["cube_green_pos"], obs["priv"]["cube_green_quat"]
    n = len(g)
    pos = g + np.array([0.0, 0.0, CUBE + 0.001])
    quat = np.stack([_yaw_quat(_yaw(gq[i]) + rng.uniform(-0.3, 0.3)) for i in range(n)])
    sim.set_object_pose("cube_red", list(range(n)), pos, quat)
    for _ in range(6):  # let it settle
        obs, _ = sim.step_chunk(sim.hold_action()[:, None, :])
    return obs


def _swapped(obs) -> np.ndarray:
    pr = obs["priv"]
    red, green = pr["cube_red_pos"], pr["cube_green_pos"]
    e1 = np.linalg.norm(red[:, :2] - pr["cube_green_init"][:, :2], axis=1)
    e2 = np.linalg.norm(green[:, :2] - pr["cube_red_init"][:, :2], axis=1)
    on_table = (red[:, 2] < REST_Z + 0.01) & (green[:, 2] < REST_Z + 0.01)
    return (e1 < 0.025) & (e2 < 0.025) & on_table & (obs["gripper"] > 0.5)


PUSH_CONTACT = CUBE + 0.015  # centre distance that counts as touching (cubes may be turned)


def _pushed(obs) -> np.ndarray:
    pr = obs["priv"]
    red, green = pr["cube_red_pos"], pr["cube_green_pos"]
    touching = np.linalg.norm(red[:, :2] - green[:, :2], axis=1) < PUSH_CONTACT
    never_lifted = pr["cube_red_maxz"] < REST_Z + 0.015
    green_still = np.linalg.norm(green[:, :2] - pr["cube_green_init"][:, :2], axis=1) < 0.03
    return touching & never_lifted & green_still & (red[:, 2] < REST_Z + 0.01)


_lifted = _lifted_fn("red")
_stacked = _stacked_fn("red", "green")


TASKS: dict[str, Task] = {
    "lift_red": Task("lift_red", "pick up the red cube and lift it", _lifted, max_steps=150),
    "stack_red_on_green": Task(
        "stack_red_on_green", "put the red cube on top of the green cube", _stacked, max_steps=260
    ),
    # Phase 5 (skill library) tasks
    "lift_green": Task("lift_green", "pick up the green cube and lift it", _lifted_fn("green"), max_steps=150,
                       obj="green", other="red"),
    "stack_green_on_red": Task("stack_green_on_red", "put the green cube on top of the red cube",
                               _stacked_fn("green", "red"), max_steps=260, obj="green", other="red"),
    "place_red_beside_green": Task(
        "place_red_beside_green",
        "put the red cube down on the table next to the green cube, on its left side as seen from the robot "
        "(the +y side), with the cube centres 8 cm apart", _beside, max_steps=260),
    # Phase 5b: harder tasks the library does not cover directly
    "invert_stack": Task(
        "invert_stack", "the red cube starts stacked on the green cube; invert the stack so the green cube ends up "
        "on top of the red cube", _stacked_fn("green", "red"), max_steps=450, init=_init_red_on_green),
    "swap_cubes": Task(
        "swap_cubes", "swap the two cubes: the red cube must end where the green cube started and the green cube "
        "where the red cube started (each within 2.5 cm), both resting on the table", _swapped, max_steps=650),
    "push_red_to_green": Task(
        "push_red_to_green", "push the red cube across the table until it touches the green cube, without lifting "
        "it (it must never rise more than 1.5 cm) and without moving the green cube by more than 3 cm",
        _pushed, max_steps=300),
}
