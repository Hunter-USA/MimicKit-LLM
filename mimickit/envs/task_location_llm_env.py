import torch

import envs.base_env as base_env
import envs.task_location_env as task_location_env
import envs.task_location_metric_env as task_location_metric_env
import util.generated_task as generated_task
import util.task_state as task_state

class TaskLocationLLMEnv(task_location_metric_env.TaskLocationMetricEnv):
    """
    Location task trained on an LLM-generated reward (task_code_file).

    Only the reward is replaced. Observations, dones and the inherited loc_* metrics
    don't involve the generated code, so they stay a fixed yardstick for comparing
    generated rewards.
    """

    def __init__(self, env_config, engine_config, num_envs, device, visualize, record_video=False):
        self._task_code_file = env_config["task_code_file"]
        # optional fixed check_success, used in place of the module's own (the LLM loop sets it)
        self._success_code_file = env_config.get("success_code_file", None)
        self._llm_debug_compare = env_config.get("llm_debug_compare", False)

        super().__init__(env_config=env_config, engine_config=engine_config,
                         num_envs=num_envs, device=device, visualize=visualize,
                         record_video=record_video)

        # the steps below read the engine, which only exists after the parent's setup
        task_state.check_key_bodies(env_config["key_bodies"])

        self._llm_task = generated_task.GeneratedTask(self._task_code_file, success_path=self._success_code_file)
        self._llm_task.init_terms(self._build_task_state(self._read_raw_state()))

        # largest |MimicKit reward - generated reward| since the last reset
        self._dbg_rew_diff = torch.zeros([], device=self._device, dtype=torch.float)
        return

    def set_mode(self, mode):
        super().set_mode(mode)

        if (self._mode == base_env.EnvMode.TEST):
            self._llm_task.reset()
            self._dbg_rew_diff.zero_()
        return

    def record_diagnostics(self):
        self._diagnostics.update(self._llm_task.get_diagnostics())

        if (self._llm_debug_compare):
            self._diagnostics["llm_dbg_rew_diff"] = self._dbg_rew_diff.clone()

        diag = super().record_diagnostics()
        return diag

    def save_task_code(self, out_dir):
        return self._llm_task.save_source(out_dir)

    def _read_raw_state(self):
        char_id = self._get_char_id()
        body_pos = self._engine.get_body_pos(char_id)

        raw = {
            "root_pos": self._engine.get_root_pos(char_id),
            "prev_root_pos": self._prev_root_pos,
            "root_rot": self._engine.get_root_rot(char_id),
            "root_vel": self._engine.get_root_vel(char_id),
            "root_ang_vel": self._engine.get_root_ang_vel(char_id),
            "key_body_pos": body_pos[..., self._key_body_ids, :],
            "dt": self._engine.get_timestep(),
            "tar_pos": self._tar_pos,
            "tar_speed": self._tar_speed,
        }
        return raw

    def _build_task_state(self, raw):
        return task_state.assemble_task_state(raw)

    def _update_reward(self):
        # the agent throws away rewards from the steps after an episode ends (the HLC's
        # leftover substeps), so those are neither checked nor tracked
        alive = ~self._ep_ended

        raw = self._read_raw_state()
        total, terms = self._llm_task.compute_reward(self._build_task_state(raw), mask=alive)

        # in place, since the agent holds a reference to this buffer
        self._reward_buf[:] = total

        # a fresh state, in case compute_reward modified the one it was given
        success = self._llm_task.check_success(self._build_task_state(raw))

        self._llm_task.update(terms, success, alive)

        if (self._llm_debug_compare):
            self._update_debug_compare(raw, total)
        return

    def _update_debug_compare(self, raw, total):
        # dist_threshold is compared with the squared distance in compute_location_reward,
        # so 0.5 is a radius of about 0.71 m; a matching reward has to do the same
        ref_reward = task_location_env.compute_location_reward(root_pos=raw["root_pos"],
                                                               prev_root_pos=raw["prev_root_pos"],
                                                               root_rot=raw["root_rot"],
                                                               tar_pos=raw["tar_pos"],
                                                               tar_speed=raw["tar_speed"],
                                                               dt=raw["dt"],
                                                               dist_threshold=self._dist_threshold,
                                                               pos_err_scale=self._pos_err_scale,
                                                               vel_err_scale=self._vel_err_scale,
                                                               pos_reward_w=self._pos_reward_w,
                                                               vel_reward_w=self._vel_reward_w,
                                                               face_reward_w=self._face_reward_w)

        diff = torch.max(torch.abs(ref_reward - total))
        self._dbg_rew_diff[...] = torch.maximum(self._dbg_rew_diff, diff)
        return
