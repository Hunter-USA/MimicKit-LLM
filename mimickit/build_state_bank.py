"""
Saves a bank of raw states for checking LLM-generated task code without a simulator.

Run once per task, from the repo root:

    python mimickit/build_state_bank.py --arg_file args/ase_hlc_location_llm_humanoid_sword_shield_args.txt
        --num_envs 1000 --rand_seed 1 --out_file data/task_code/state_banks/location.pt

The file holds
    raw     the env's _read_raw_state() on the CPU, plus hand-edited degenerate rows;
            pass it to task_state.assemble_task_state
    groups  {group name: [start row, end row]}, the first group is "sim"
    meta    how the bank was built
"""

import os
import sys

import numpy as np
import torch

import run
import util.mp_util as mp_util
import util.task_state as task_state
import util.torch_util as torch_util
from util.logger import Logger

SIM_GROUP = "sim"
ROWS_PER_GROUP = 32

BEHIND_DIST = 2.0     # m
LYING_ROOT_Z = 0.12   # m
LYING_MIN_KEY_Z = 0.02 # m
VEL_TOL = 1e-3        # m/s


def get_task_name(raw):
    return "location" if ("tar_pos" in raw) else "steering"

def copy_raw(raw):
    # some entries are live env buffers, so everything has to be cloned
    out = dict()
    for key, val in raw.items():
        out[key] = val.detach().cpu().clone() if torch.is_tensor(val) else val
    return out

def select_rows(raw, ids):
    return {key: (val[ids].clone() if torch.is_tensor(val) else val) for key, val in raw.items()}

def concat_rows(raws):
    out = dict()
    for key, val in raws[0].items():
        out[key] = torch.cat([r[key] for r in raws], dim=0) if torch.is_tensor(val) else val
    return out

def calc_fd_vel(raw):
    return (raw["root_pos"] - raw["prev_root_pos"]) / raw["dt"]

def calc_heading_dir(root_rot):
    heading_rot = torch_util.calc_heading_quat(root_rot)
    forward = torch.zeros_like(root_rot[..., 0:3])
    forward[..., 0] = 1.0
    return torch_util.quat_rotate(heading_rot, forward)[..., 0:2]


# Degenerate rows. Each function edits copies of sim rows in place. Generated code may use
# root_vel or (root_pos - prev_root_pos) / dt, so the two have to agree in every edited row.

def edit_target_at_root(raw):
    n = raw["root_pos"].shape[0]
    half = n // 2
    raw["tar_pos"][:half] = raw["root_pos"][:half]
    raw["tar_pos"][half:, 0:2] = raw["root_pos"][half:, 0:2]
    raw["tar_pos"][half:, 2] = 0.0
    raw["root_vel"][:] = calc_fd_vel(raw)
    return

def edit_on_command(raw):
    vel = torch.zeros_like(raw["root_vel"])
    vel[..., 0:2] = raw["tar_speed"].unsqueeze(-1) * raw["tar_dir"]
    raw["prev_root_pos"][:] = raw["root_pos"] - raw["dt"] * vel
    raw["root_vel"][:] = vel
    return

def edit_zero_velocity(raw):
    raw["prev_root_pos"][:] = raw["root_pos"]
    raw["root_vel"][:] = 0.0
    raw["root_ang_vel"][:] = 0.0
    return

def edit_facing_opposite(raw):
    heading_dir = calc_heading_dir(raw["root_rot"])
    if (get_task_name(raw) == "location"):
        raw["tar_pos"][..., 0:2] = raw["root_pos"][..., 0:2] - BEHIND_DIST * heading_dir
    else:
        raw["face_dir"][:] = -heading_dir
    raw["root_vel"][:] = calc_fd_vel(raw)
    return

def edit_lying(raw):
    n = raw["root_pos"].shape[0]
    old_pos = raw["root_pos"].clone()
    old_rot = raw["root_rot"].clone()

    # forward is +x: on the back it points up, on the front down
    half_angle = 0.25 * np.pi
    tilts = torch.tensor([[0.0, -np.sin(half_angle), 0.0, np.cos(half_angle)],  # back
                          [0.0, np.sin(half_angle), 0.0, np.cos(half_angle)],   # front
                          [-np.sin(half_angle), 0.0, 0.0, np.cos(half_angle)],  # left side
                          [np.sin(half_angle), 0.0, 0.0, np.cos(half_angle)]],  # right side
                         dtype=old_rot.dtype)
    tilt = tilts[torch.arange(n) % tilts.shape[0]]

    z_axis = torch.zeros_like(old_pos)
    z_axis[..., 2] = 1.0
    yaw = torch_util.axis_angle_to_quat(z_axis, 2.0 * np.pi * torch.rand(n))
    new_rot = torch_util.quat_mul(yaw, tilt)

    new_pos = old_pos.clone()
    new_pos[..., 2] = LYING_ROOT_Z

    # rotate the whole character rigidly about the root
    num_keys = raw["key_body_pos"].shape[1]
    delta_rot = torch_util.quat_mul(new_rot, torch_util.quat_conjugate(old_rot))
    delta_rot = delta_rot.unsqueeze(1).repeat(1, num_keys, 1)
    offset = raw["key_body_pos"] - old_pos.unsqueeze(1)
    offset = torch_util.quat_rotate(delta_rot.reshape(-1, 4), offset.reshape(-1, 3)).reshape(n, num_keys, 3)
    key_pos = new_pos.unsqueeze(1) + offset
    key_pos[..., 2] = torch.clamp_min(key_pos[..., 2], LYING_MIN_KEY_Z)

    raw["root_pos"][:] = new_pos
    raw["root_rot"][:] = new_rot
    raw["key_body_pos"][:] = key_pos
    edit_zero_velocity(raw)
    return

EDITS = {
    "location": {
        "target_at_root": edit_target_at_root,
        "zero_velocity": edit_zero_velocity,
        "facing_opposite": edit_facing_opposite,
        "lying": edit_lying,
    },
    "steering": {
        "on_command": edit_on_command, # steering has no target to stand on
        "zero_velocity": edit_zero_velocity,
        "facing_opposite": edit_facing_opposite,
        "lying": edit_lying,
    },
}

def build_bank(sim_raw, source_ids):
    """
    source_ids: sim rows the degenerate rows are copied from, each used at most once.
    Returns (raw, groups).
    """
    edits = EDITS[get_task_name(sim_raw)]
    if (len(source_ids) < len(edits) * ROWS_PER_GROUP):
        raise ValueError("need {} source rows for the degenerate groups, got {}".format(
            len(edits) * ROWS_PER_GROUP, len(source_ids)))

    parts = [sim_raw]
    num_rows = sim_raw["root_pos"].shape[0]
    groups = {SIM_GROUP: [0, num_rows]}

    for i, (name, edit_fn) in enumerate(edits.items()):
        ids = source_ids[i * ROWS_PER_GROUP:(i + 1) * ROWS_PER_GROUP]
        part = select_rows(sim_raw, ids)
        edit_fn(part)
        parts.append(part)
        groups[name] = [num_rows, num_rows + ROWS_PER_GROUP]
        num_rows += ROWS_PER_GROUP

    return concat_rows(parts), groups

def check_bank(raw, groups):
    n = raw["root_pos"].shape[0]
    for key, val in raw.items():
        if (torch.is_tensor(val)):
            if (val.shape[0] != n):
                raise ValueError("'{}' has {} rows, expected {}".format(key, val.shape[0], n))
            if (not torch.isfinite(val).all()):
                raise ValueError("'{}' has non-finite values".format(key))

    quat_err = torch.abs(torch.norm(raw["root_rot"], dim=-1) - 1.0).max().item()
    if (quat_err > 1e-4):
        raise ValueError("root_rot is not unit length, error {}".format(quat_err))

    end = 0
    for name, (start, stop) in groups.items():
        if (start != end or stop <= start):
            raise ValueError("group '{}' [{}, {}] does not follow row {}".format(name, start, stop, end))
        end = stop
    if (end != n):
        raise ValueError("groups cover {} of {} rows".format(end, n))

    # edited rows only: the engine's velocity is instantaneous, while the finite difference
    # averages over the step, so sim rows differ slightly
    edited = groups[SIM_GROUP][1]
    vel_err = torch.norm((calc_fd_vel(raw) - raw["root_vel"])[..., 0:2], dim=-1)
    if (vel_err[edited:].numel() > 0 and vel_err[edited:].max().item() > VEL_TOL):
        row = edited + torch.argmax(vel_err[edited:]).item()
        raise ValueError("row {}: root_vel and (root_pos - prev_root_pos) / dt differ by {} m/s".format(
            row, vel_err[row].item()))

    speed = torch.norm(calc_fd_vel(raw)[:edited], dim=-1)
    if (not (speed.median().item() > 0.0)):
        raise ValueError("sim rows are not moving")

    task_state.assemble_task_state(raw)

    Logger.print("Sim rows: speed min {:.3f}, median {:.3f}, max {:.3f} m/s".format(
        speed.min().item(), speed.median().item(), speed.max().item()))
    Logger.print("Sim rows: |root_vel - finite difference| median {:.4f}, max {:.4f} m/s".format(
        vel_err[:edited].median().item(), vel_err[:edited].max().item()))
    if (edited < n):
        Logger.print("Edited rows: |root_vel - finite difference| max {:.2e} m/s".format(vel_err[edited:].max().item()))
    return

def sample_sim_rows(env, agent, hlc_steps, num_envs, device):
    num_resets = 0
    with torch.no_grad():
        agent._curr_obs, agent._curr_info = agent._reset_envs()

        for i in range(hlc_steps):
            # _step_env normalizes the latent
            action = torch.randn([num_envs, agent._latent_dim], device=device)
            _, _, done, _ = agent._step_env(action)

            # no reset after the last step: it would move the root but not _prev_root_pos
            if (i < hlc_steps - 1):
                num_resets += (done != 0).sum().item()
                agent._curr_obs, agent._curr_info = agent._reset_done_envs(done)

        raw = copy_raw(env._read_raw_state())
        ended = env._ep_ended.detach().cpu().clone()

    Logger.print("Resets along the way: {}, envs ended in the last HLC step: {}".format(
        num_resets, ended.sum().item()))
    return raw, ended

def main(argv):
    args = run.load_args(argv)
    device = args.parse_strings("devices", ["cuda:0"])[0]
    num_envs = args.parse_int("num_envs", 1000)
    hlc_steps = args.parse_int("hlc_steps", 5)
    seed = args.parse_int("rand_seed", -1)
    out_file = args.parse_string("out_file")
    assert(out_file != ""), "--out_file is required"
    assert(hlc_steps > 0)

    mp_util.init(0, 1, device, 6000)
    run.set_rand_seed(args)

    env = run.build_env(args, num_envs, device, visualize=False)
    agent = run.build_agent(args, env, device)

    sim_raw, ended = sample_sim_rows(env, agent, hlc_steps, num_envs, device)
    source_ids = (~ended).nonzero(as_tuple=False).flatten()
    raw, groups = build_bank(sim_raw, source_ids)
    check_bank(raw, groups)

    meta = {"task": get_task_name(raw), "seed": seed, "hlc_steps": hlc_steps}
    out_dir = os.path.dirname(out_file)
    if (out_dir != ""):
        os.makedirs(out_dir, exist_ok=True)
    torch.save({"raw": raw, "groups": groups, "meta": meta}, out_file)

    Logger.print("Saved {} rows to {}: {}".format(raw["root_pos"].shape[0], out_file, groups))
    return

if __name__ == "__main__":
    main(sys.argv)
