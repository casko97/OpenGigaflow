"""Roll out a checkpoint in the disturbed eval and keep only the raw per-step recordings."""

import sys
from opengigaflow import rl
from opengigaflow.ocean.evaluation_utils import evaluation_utils
import importlib
import os

MODEL = os.environ["MODEL"]
if __name__ == "__main__":
    out, n, seed, device = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    rl.bind_process_to_gpu_numa_node = lambda *a: None
    rl.drive_eval_replay._render_eval_replays = lambda *a, **k: None
    ov = [
        f"load_model_path={MODEL}",
        f"train.device={device}",
        "train.precision=float32",
        "train.compile=false",
        "vec.num_envs=6",
        f"eval.num_scenarios={n}",
        "eval.render_scenarios=true",
        "eval.capture_observations=false",
        f"eval.scenario_offset={seed}",
        "env.dt=0.3",
        "env.scenario_length=400",
        "env.partner_blindness_prob=0.05",
        "env.partner_blindness_prob_min=0.05",
        "env.partner_blindness_trigger_prob=1.0",
        "env.phantom_braking_prob=0.1",
        "env.phantom_braking_trigger_prob=0.03",
        "env.scripted_pedestrian_ratio=0.3",
        "env.pose_noise_xy_m=0.025",
        "env.pose_noise_yaw_deg=0.25",
    ] + sys.argv[5:]
    sys.argv = [sys.argv[0]] + ov
    rl.eval(rl.ENV_NAME, benchmark_names="selfplay_fast", eval_output_dir=out, eval_output_subdir="rec")
