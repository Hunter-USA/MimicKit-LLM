"""
Reference task module: MimicKit's steering reward in task_template.py format.

This is the known-correct answer for the tests and for llm_debug_compare, so the math
copies compute_steering_reward (envs/task_steering_env.py) operation for operation.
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
    tar_dir = state["tar_dir"]
    tar_speed = state["tar_speed"]
    face_dir = state["face_dir"]
    dt = state["dt"]

    vel_err_scale = 2.0

    vel_w = 0.7
    face_w = 0.3

    # finite difference velocity, which differs slightly from state["root_vel"]
    delta_root_pos = root_pos - prev_root_pos
    root_vel = delta_root_pos / dt

    tar_vel = tar_speed.unsqueeze(-1) * tar_dir
    tar_vel_err = tar_vel - root_vel[..., :2]
    tar_vel_err = torch.sum(torch.square(tar_vel_err), dim=-1)
    vel_r = torch.exp(-vel_err_scale * tar_vel_err)

    # standing still does not count as the wrong direction here (<), unlike location (<=)
    proj_speed = torch.sum(tar_dir * root_vel[..., :2], dim=-1)
    wrong_dir = proj_speed < 0
    vel_r[wrong_dir] = 0

    heading_rot = torch_util.calc_heading_quat(root_rot)
    char_face_dir = torch.zeros_like(root_pos)
    char_face_dir[..., 0] = 1.0
    char_face_dir = torch_util.quat_rotate(heading_rot, char_face_dir)
    face_err = torch.sum(face_dir * char_face_dir[..., 0:2], dim=-1)
    face_r = torch.clamp_min(face_err, 0.0)

    terms = {
        "vel": vel_r,
        "face": face_r,
    }

    total = vel_w * vel_r + face_w * face_r
    return total, terms

def check_success(state):
    root_pos = state["root_pos"]
    prev_root_pos = state["prev_root_pos"]
    root_rot = state["root_rot"]
    tar_dir = state["tar_dir"]
    tar_speed = state["tar_speed"]
    face_dir = state["face_dir"]
    dt = state["dt"]

    # same as metric_vel_tol and metric_face_tol_deg in the steering env configs
    vel_tol = 0.3 # m/s
    face_tol = 30.0 * torch.pi / 180.0 # rad

    delta_root_pos = root_pos - prev_root_pos
    root_vel = delta_root_pos / dt

    tar_vel = tar_speed.unsqueeze(-1) * tar_dir
    vel_err = torch.linalg.norm(tar_vel - root_vel[..., 0:2], dim=-1)

    heading = torch_util.calc_heading(root_rot)
    tar_heading = torch.atan2(face_dir[..., 1], face_dir[..., 0])
    face_err = torch.abs(torch_util.normalize_angle(heading - tar_heading))

    success = (vel_err <= vel_tol) & (face_err <= face_tol)
    return success
