import argparse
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
from package.agent.vi import VI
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
    "vi": {
        "config_path": Path("config/algorithm/vi.yaml"),
        "agent_cls": VI,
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
    if algo_name == "vi":
        return VI(env, **params_agent), env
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
        convergence_mean = (
            f"{row['convergence_mean']:.1f}"
            if row["convergence_mean"] is not None
            else "N/A"
        )
        convergence_std = (
            f"{row['convergence_std']:.1f}"
            if row["convergence_std"] is not None
            else "N/A"
        )
        lines.append(
            f"| {row['algorithm']} | {row['final_eval_mean']:.6f} | {row['final_eval_std']:.6f} | "
            f"{convergence_mean} | {convergence_std} |"
        )

    with open(path_md, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")



def run_multi_seed_value_iteration(repo_root: Path, params_agent_base: dict,
                                   params_env: dict, seeds: list[int], output_dir: Path):
    if not seeds:
        raise ValueError("At least one seed is required.")

    base_log = repo_root / Path(params_agent_base["path_log"])
    first_seed = seeds[0]
    set_global_seed(first_seed)

    params_agent = deepcopy(params_agent_base)
    params_agent["path_log"] = str(base_log / f"seed_{first_seed}")
    params_agent["n_runs"] = 1
    env = System(structure_function, **params_env)
    agent = VI(env, **params_agent)

    print(f"[vi] seed={first_seed} -> planning")
    agent.train(Path(params_agent["path_log"]))

    eval_means = []
    for seed in seeds:
        set_global_seed(seed)
        eval_env = System(structure_function, **params_env)
        path_log = base_log / f"seed_{seed}"
        structural_log = (
            path_log
            if params_agent["is_structural_dependence"]
            else path_log / "no_structural"
        )
        structural_log.mkdir(parents=True, exist_ok=True)
        torch.save(agent.policy, structural_log / "policy.pt")

        print(f"[vi] seed={seed} -> evaluating")
        mean, _ = agent.evaluate(eval_env, path_log)
        eval_means.append(mean)

    final_eval_mean = float(np.mean(eval_means))
    final_eval_std = float(np.std(eval_means))
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save([final_eval_mean], output_dir / "vi_cost_rate_eval_mean.pt")
    torch.save([final_eval_std], output_dir / "vi_cost_rate_eval_std.pt")
    with open(output_dir / "vi_summary.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "final_eval_mean": final_eval_mean,
                "final_eval_std": final_eval_std,
                "convergence_step_mean": None,
                "convergence_step_std": None,
                "convergence_step_per_seed": [],
            },
            file,
            indent=2,
        )
    return {
        "algorithm": "vi",
        "final_eval_mean": final_eval_mean,
        "final_eval_std": final_eval_std,
        "convergence_mean": None,
        "convergence_std": None,
    }


def run_multi_seed_for_algorithm(repo_root: Path, algo_name: str, seeds: list[int], output_dir: Path):
    cfg = ALGORITHM_CONFIG[algo_name]
    params_agent_base = load_yaml(repo_root / cfg["config_path"])
    params_env = load_yaml(repo_root / Path("config/env/env.yaml"))

    if algo_name == "vi":
        return run_multi_seed_value_iteration(
            repo_root, params_agent_base, params_env, seeds, output_dir
        )

    base_log = repo_root / Path(params_agent_base["path_log"])
    base_model = Path(params_agent_base["path_model"])

    step_ref = None
    train_curves = []
    eval_curves = []
    convergence_steps = []
    for seed in seeds:
        set_global_seed(seed)

        params_agent = deepcopy(params_agent_base)
        params_agent["run_mode"] = 1
        params_agent["path_log"] = str(base_log / f"seed_{seed}")
        params_agent["path_model"] = str(base_model / f"seed_{seed}")

        agent, env = build_agent_and_env(algo_name, params_agent, params_env)
        path_log = Path(params_agent["path_log"])

        print(f"[{algo_name}] seed={seed} -> training")
        path_model = Path(params_agent["path_model"])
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

    summary = aggregate_across_seeds(step_ref, train_curves, eval_curves, convergence_steps)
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
    return parser.parse_args()



def main():
    args = parse_args()

    repo_root = Path.cwd()
    output_dir = repo_root / Path(args.output_dir)
    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    report_rows = []
    for algo_name in args.algorithms:
        row = run_multi_seed_for_algorithm(repo_root, algo_name, seeds, output_dir)
        report_rows.append(row)

    save_markdown_report(output_dir, report_rows)

    print("\nSeed-averaged summary:")
    for row in report_rows:
        convergence_mean = (
            f"{row['convergence_mean']:.1f}"
            if row["convergence_mean"] is not None
            else "N/A"
        )
        convergence_std = (
            f"{row['convergence_std']:.1f}"
            if row["convergence_std"] is not None
            else "N/A"
        )
        print(
            f"{row['algorithm']}: final_eval_mean={row['final_eval_mean']:.6f}, "
            f"final_eval_std={row['final_eval_std']:.6f}, "
            f"convergence_mean={convergence_mean}, "
            f"convergence_std={convergence_std}"
        )


if __name__ == "__main__":
    main()
