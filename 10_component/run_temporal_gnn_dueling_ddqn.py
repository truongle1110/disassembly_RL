import torch
import yaml

from pathlib import Path
from package.env.system import System
from config.env.system_structure import structure_function
from package.agent.temporal_gnn_dueling_ddqn import TemporalGnnDuelingDdqn


# Path config
path_params_agent = 'config/algorithm/temporal_gnn_dueling_ddqn.yaml'
path_params_env = 'config/env/env.yaml'
path_parent = Path.cwd()

# Load params for configuring agent and environment
with open(path_parent.joinpath(path_params_agent)) as file:
    params_agent = yaml.full_load(file)

with open(path_parent.joinpath(path_params_env)) as file:
    params_env = yaml.full_load(file)

# Initialize environment
env = System(structure_function, **params_env)

# Initialize agent
device = torch.device(params_agent['gpu'] if torch.cuda.is_available() else 'cpu')
agent = TemporalGnnDuelingDdqn(
    env.n_components,
    env.n_c_actions,
    env.n_c_states,
    device,
    graph_adj=params_env['disassembly_matrix'],
    **params_agent,
)

# Train or evaluate
mode = params_agent['run_mode']
path_model = Path(params_agent['path_model'])
path_log = path_parent.joinpath(params_agent['path_log'])

if mode == 1:
    agent.train(env, path_model, path_log)
else:
    agent.evaluate(env, path_model, path_log)
