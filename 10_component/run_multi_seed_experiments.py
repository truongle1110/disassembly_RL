import argparse
import datetime
import json
import os
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

# Use a non-interactive backend so multi-seed runs do not block on plt.show().
os.environ.setdefault("MPLBACKEND", "Agg")

from config.env.system_structure import structure_function
from package.agent.double_dqn import DoubleDqn
from package.agent.dueling_ddqn import DuelingDdqn
from package.agent.gnn_dueling_ddqn import GnnDuelingDdqn
from package.agent.ppo import Ppo
from package.agent.temporal_gnn_dueling_ddqn import TemporalGnnDuelingDdqn
from package.env.system import System


ALGORITHM_CONFIG = {
    "double_dqn": {
        "config_path": Path("config/algorithm/double_dqn.yaml"),
        "agent_cls": DoubleDqn,
        "requires_graph": False,
    },
    "dueling_ddqn": {
        "config_path": Path("config/algorithm/dueling_ddqn.yaml"),
        "agent_cls": DuelingDdqn,
        "requires_graph": False,
    },
    "gnn_dueling_ddqn": {
        "config_path": Path("config/algorithm/gnn_dueling_ddqn.yaml"),
        "agent_cls": GnnDuelingDdqn,
        "requires_graph": True,
    },
    "temporal_gnn_dueling_ddqn": {
        "config_path": Path("config/algorithm/temporal_gnn_dueling_ddqn.yaml"),
        "agent_cls": TemporalGnnDuelingDdqn,
        "requires_graph": True,
    },
    "ppo": {
        "config_path": Path("config/algorithm/ppo.yaml"),
        "agent_cls": Ppo,
        "requires_graph": False,
    },
}


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False



def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)



def build_agent_and_env(algo_name: str, params_agent: dict, params_env: dict):
    env = System(structure_function, **params_env)
    device = torch.device(params_agent["gpu"] if torch.cuda.is_available() else "cpu")

    cfg = ALGORITHM_CONFIG[algo_name]
    agent_cls = cfg["agent_cls"]

    kwargs = {}
    if cfg["requires_graph"]:
        kwargs["graph_adj"] = params_env["disassembly_matrix"]

    agent = agent_cls(
        env.n_components,
        env.n_c_actions,
        env.n_c_states,
        device,
        **kwargs,
        **params_agent,
    )
    return agent, env



def compute_convergence_step(steps, eval_cost_rate):
    values = np.array(eval_cost_rate, dtype=float)
    steps = np.array(steps, dtype=int)

    if values.size == 0:
        return None
    if values.size == 1:
        return int(steps[0])

    start = float(values[0])
    final = float(values[-1])
    # 95% of the seed-specific improvement in cost-rate.
    threshold = final + 0.05 * (start - final)

    idx = np.where(values <= threshold)[0]
    if idx.size == 0:
        return int(steps[-1])
    return int(steps[idx[0]])



def aggregate_across_seeds(step_list, train_curves, eval_curves, convergence_steps):
    steps = np.array(step_list, dtype=int)
    train_arr = np.array(train_curves, dtype=float)
    eval_arr = np.array(eval_curves, dtype=float)
    conv_arr = np.array(convergence_steps, dtype=float)

    return {
        "steps": steps,
        "mean_cost_rate_train": train_arr.mean(axis=0),
        "std_cost_rate_train": train_arr.std(axis=0),
        "mean_cost_rate_eval": eval_arr.mean(axis=0),
        "std_cost_rate_eval": eval_arr.std(axis=0),
        "convergence_step_mean": float(conv_arr.mean()),
        "convergence_step_std": float(conv_arr.std()),
        "convergence_step_per_seed": convergence_steps,
    }


def _training_time_to_seconds(value):
    if isinstance(value, datetime.timedelta):
        return float(value.total_seconds())
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _load_training_time_seconds(path: Path):
    if not path.exists():
        return None
    raw = torch.load(path, weights_only=False)
    return _training_time_to_seconds(raw)


def _cleanup_seed_logs(path_log: Path, keep_training_time: bool = False) -> None:
    # Safety guard: never delete seed logs from data/.
    if "data" in {part.lower() for part in path_log.parts}:
        return

    files_to_remove = [
        path_log / "step.pt",
        path_log / "cost_rate_train.pt",
        path_log / "cost_rate.pt",
    ]
    if not keep_training_time:
        files_to_remove.append(path_log / "training_time.pt")

    for path in files_to_remove:
        if path.exists():
            path.unlink()


def _cleanup_seed_policies(path_model: Path) -> None:
    for path in path_model.glob("policy_*.pt"):
        if path.exists():
            path.unlink()



def save_aggregates(output_dir: Path, algo_name: str, summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(summary["steps"].tolist(), output_dir / f"{algo_name}_step.pt")
    torch.save(summary["mean_cost_rate_train"].tolist(), output_dir / f"{algo_name}_cost_rate_train_mean.pt")
    torch.save(summary["std_cost_rate_train"].tolist(), output_dir / f"{algo_name}_cost_rate_train_std.pt")
    torch.save(summary["mean_cost_rate_eval"].tolist(), output_dir / f"{algo_name}_cost_rate_eval_mean.pt")
    torch.save(summary["std_cost_rate_eval"].tolist(), output_dir / f"{algo_name}_cost_rate_eval_std.pt")

    json_payload = {
        "convergence_step_mean": summary["convergence_step_mean"],
        "convergence_step_std": summary["convergence_step_std"],
        "convergence_step_per_seed": summary["convergence_step_per_seed"],
        "training_time_mean_seconds": summary.get("training_time_mean_seconds"),
        "training_time_std_seconds": summary.get("training_time_std_seconds"),
        "training_time_per_seed_seconds": summary.get("training_time_per_seed_seconds", []),
    }
    with open(output_dir / f"{algo_name}_summary.json", "w", encoding="utf-8") as file:
        json.dump(json_payload, file, indent=2)



def save_markdown_report(output_dir: Path, report_rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path_md = output_dir / "multi_seed_summary.md"

    lines = [
        "# Multi-seed (10 seeds) Results",
        "",
        "Results are averaged across random seeds for evaluation cost-rate and convergence statistics.",
        "",
        "| Algorithm | Mean eval cost-rate (final checkpoint) | Std eval cost-rate (final checkpoint) | Mean convergence step | Std convergence step |",
        "|---|---:|---:|---:|---:|",
    ]

    for row in report_rows:
        lines.append(
            f"| {row['algorithm']} | {row['final_eval_mean']:.6f} | {row['final_eval_std']:.6f} | "
            f"{row['convergence_mean']:.1f} | {row['convergence_std']:.1f} |"
        )

    with open(path_md, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")



def run_multi_seed_for_algorithm(repo_root: Path, algo_name: str, seeds: list[int], output_dir: Path, keep_seed_logs: bool):
    cfg = ALGORITHM_CONFIG[algo_name]
    params_agent_base = load_yaml(repo_root / cfg["config_path"])
    params_env = load_yaml(repo_root / Path("config/env/env.yaml"))

    base_log = repo_root / Path(params_agent_base["path_log"])
    base_model = Path(params_agent_base["path_model"])

    step_ref = None
    train_curves = []
    eval_curves = []
    convergence_steps = []
    training_times_sec = []

    for seed in seeds:
        set_global_seed(seed)

        params_agent = deepcopy(params_agent_base)
        params_agent["run_mode"] = 1
        params_agent["path_log"] = str(base_log / f"seed_{seed}")
        params_agent["path_model"] = str(base_model / f"seed_{seed}")

        agent, env = build_agent_and_env(algo_name, params_agent, params_env)
        path_model = Path(params_agent["path_model"])
        path_log = Path(params_agent["path_log"])

        print(f"[{algo_name}] seed={seed} -> training")
        agent.train(env, path_model, path_log)

        params_agent_eval = deepcopy(params_agent)
        params_agent_eval["run_mode"] = 0
        agent_eval, env_eval = build_agent_and_env(algo_name, params_agent_eval, params_env)

        print(f"[{algo_name}] seed={seed} -> evaluating")
        agent_eval.evaluate(env_eval, path_model, path_log)

        structural_log = path_log if params_agent["is_structural_dependence"] else (path_log / "no_structural")
        steps = torch.load(structural_log / "step.pt", weights_only=False)
        train_cost_rate = torch.load(structural_log / "cost_rate_train.pt", weights_only=False)
        eval_cost_rate = torch.load(structural_log / "cost_rate.pt", weights_only=False)
        training_time_sec = _load_training_time_seconds(path_log / "training_time.pt")

        if step_ref is None:
            step_ref = list(steps)
        else:
            if list(steps) != step_ref:
                raise ValueError(
                    f"Step checkpoints mismatch for seed {seed}. Expected {len(step_ref)} checkpoints, got {len(steps)}."
                )

        train_curves.append(list(train_cost_rate))
        eval_curves.append(list(eval_cost_rate))
        convergence_steps.append(compute_convergence_step(steps, eval_cost_rate))
        if training_time_sec is not None:
            training_times_sec.append(training_time_sec)

        if not keep_seed_logs:
            _cleanup_seed_logs(path_log, keep_training_time=False)
            if structural_log != path_log:
                _cleanup_seed_logs(structural_log, keep_training_time=False)
            _cleanup_seed_policies(Path(params_agent["path_model"]) / ("structural" if params_agent["is_structural_dependence"] else "no_structural"))

    summary = aggregate_across_seeds(step_ref, train_curves, eval_curves, convergence_steps)
    if len(training_times_sec) > 0:
        summary["training_time_mean_seconds"] = float(np.mean(training_times_sec))
        summary["training_time_std_seconds"] = float(np.std(training_times_sec))
        summary["training_time_per_seed_seconds"] = training_times_sec
    else:
        summary["training_time_mean_seconds"] = None
        summary["training_time_std_seconds"] = None
        summary["training_time_per_seed_seconds"] = []
    save_aggregates(output_dir, algo_name, summary)

    return {
        "algorithm": algo_name,
        "final_eval_mean": float(summary["mean_cost_rate_eval"][-1]),
        "final_eval_std": float(summary["std_cost_rate_eval"][-1]),
        "convergence_mean": summary["convergence_step_mean"],
        "convergence_std": summary["convergence_step_std"],
    }



def parse_args():
    parser = argparse.ArgumentParser(
        description="Run train/eval under multiple random seeds and report seed-averaged statistics."
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=list(ALGORITHM_CONFIG.keys()),
        choices=list(ALGORITHM_CONFIG.keys()),
        help="Algorithms to run.",
    )
    parser.add_argument("--n-seeds", type=int, default=10, help="Number of random seeds.")
    parser.add_argument("--seed-start", type=int, default=0, help="First seed value.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/comparison/multi_seed",
        help="Directory for seed-aggregated outputs.",
    )
    parser.add_argument(
        "--keep-seed-logs",
        action="store_true",
        help="Keep per-seed .pt logs instead of deleting them after aggregation.",
    )
    return parser.parse_args()



def main():
    args = parse_args()

    repo_root = Path.cwd()
    output_dir = repo_root / Path(args.output_dir)
    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    report_rows = []
    for algo_name in args.algorithms:
        row = run_multi_seed_for_algorithm(repo_root, algo_name, seeds, output_dir, args.keep_seed_logs)
        report_rows.append(row)

    save_markdown_report(output_dir, report_rows)

    print("\nSeed-averaged summary:")
    for row in report_rows:
        print(
            f"{row['algorithm']}: final_eval_mean={row['final_eval_mean']:.6f}, "
            f"final_eval_std={row['final_eval_std']:.6f}, "
            f"convergence_mean={row['convergence_mean']:.1f}, "
            f"convergence_std={row['convergence_std']:.1f}"
        )


if __name__ == "__main__":
    main()
