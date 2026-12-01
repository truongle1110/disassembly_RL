import argparse
from pathlib import Path

import numpy as np
import yaml

from config.env.system_structure import structure_function
from package.agent.vi import VI
from package.env.system import System


def small_system_structure(state):
    return np.prod(state)


def main():
    parser = argparse.ArgumentParser(description="Run Value Iteration.")
    parser.add_argument(
        "--small-system",
        action="store_true",
        help="Run the capped augmented-state planner on a 2-component system.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    with (root / "config/algorithm/vi.yaml").open(encoding="utf-8") as file:
        params_agent = yaml.safe_load(file)
    with (root / "config/env/env.yaml").open(encoding="utf-8") as file:
        params_env = yaml.safe_load(file)

    if args.small_system:
        params_env.update(
            n_components=2,
            types=[0, 1],
            disassembly_matrix=[[1, 1], [0, 1]],
            theta=params_env["theta"][:2],
            p_frag=params_env["p_frag"][:2],
            gamma_min=params_env["gamma_min"][:2],
            gamma_max=params_env["gamma_max"][:2],
            disassembly_cost=params_env["disassembly_cost"][:2],
        )
        structure = small_system_structure
        params_agent["path_log"] = "data/vi_small"
    else:
        structure = structure_function

    env = System(structure, **params_env)
    agent = VI(env, **params_agent)
    path_log = root / params_agent["path_log"]

    if params_agent["run_mode"] == 1:
        agent.train(path_log)
    else:
        mean, std = agent.evaluate(env, path_log)
        print(f"Evaluation cost rate: {mean:.4f} +/- {std:.4f}")


if __name__ == "__main__":
    main()
