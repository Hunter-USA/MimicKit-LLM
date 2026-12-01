"""
Reference task module: MimicKit's location reward in task_template.py format.

This is the known-correct answer for the tests and for llm_debug_compare, so the math
copies compute_location_reward (envs/task_location_env.py) operation for operation.
Don't simplify it: the difference from MimicKit should be exactly 0 when both run
without TorchScript (PYTORCH_JIT=0). In a normal sim run, llm_dbg_rew_diff is about
2e-7, because MimicKit's side is a torch.jit.script function and this one isn't.
"""

import torch

import util.torch_util as torch_util

REWARD_FN = "compute_reward"
SUCCESS_FN = "check_success"

REWARD_MIN = 0.0
REWARD_MAX = 1.0


def compute_reward(state):
    root_pos = state["root_pos"]
    prev_root_pos = state["prev_root_pos"]
    root_rot = state["root_rot"]
    tar_pos = state["tar_pos"]
    tar_speed = state["tar_speed"]
    dt = state["dt"]

    pos_err_scale = 0.5
    vel_err_scale = 4.0
    # compared with the squared distance, as in MimicKit, so this is a radius of about
    # 0.71 m; it is not the 0.5 m success distance in check_success
    dist_threshold = 0.5

    pos_w = 0.5
    vel_w = 0.4
    face_w = 0.1

    pos_diff = tar_pos - root_pos
    pos_err = pos_diff[..., 0] * pos_diff[..., 0] + pos_diff[..., 1] * pos_diff[..., 1]
    pos_r = torch.exp(-pos_err_scale * pos_err)

    tar_dir = tar_pos - root_pos
    tar_dir = tar_dir[..., 0:2]
    tar_dir = torch.nn.functional.normalize(tar_dir, dim=-1)

    # finite difference velocity, which differs slightly from state["root_vel"]
    delta_root_pos = root_pos - prev_root_pos
    root_vel = delta_root_pos / dt
    tar_dir_speed = torch.sum(tar_dir * root_vel[..., :2], dim=-1)
    tar_vel_err = tar_speed - tar_dir_speed
    tar_vel_err = torch.clamp_min(tar_vel_err, 0.0)
    vel_r = torch.exp(-vel_err_scale * (tar_vel_err * tar_vel_err))

    # standing still counts as the wrong direction here (<=), unlike steering (<)
    wrong_dir = tar_dir_speed <= 0
    vel_r[wrong_dir] = 0

    heading_rot = torch_util.calc_heading_quat(root_rot)
    facing_dir = torch.zeros_like(root_pos)
    facing_dir[..., 0] = 1.0
    facing_dir = torch_util.quat_rotate(heading_rot, facing_dir)
    facing_err = torch.sum(tar_dir * facing_dir[..., 0:2], dim=-1)
    face_r = torch.clamp_min(facing_err, 0.0)

    # must come after the wrong_dir zeroing, which it overrides near the target
    dist_mask = pos_err < dist_threshold
    face_r[dist_mask] = 1.0
    vel_r[dist_mask] = 1.0

    terms = {
        "pos": pos_r,
        "vel": vel_r,
        "face": face_r,
    }

    total = pos_w * pos_r + vel_w * vel_r + face_w * face_r
    return total, terms

def check_success(state):
    root_pos = state["root_pos"]
    tar_pos = state["tar_pos"]

    # m, horizontal
    success_dist = 0.5

    diff = tar_pos[..., 0:2] - root_pos[..., 0:2]
    dist = torch.norm(diff, dim=-1)

    success = dist < success_dist
    return success
