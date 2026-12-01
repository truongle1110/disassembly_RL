import datetime
from itertools import product
from pathlib import Path

import numpy as np
import torch

from package.env.system import System
from package.utility.action_manipulation import check_wrong_action
from package.utility.state_action_space import create_action_space, create_state_space, create_state_to_id
from package.utility.structural_dependence import compute_affected_components, update_transition_matrix


class VI:
    """Tabular VI with a capped structural-impact counter per component.

    The transition matrix is tracked exactly through max_structural_updates;
    further impacts keep the planner at that capped matrix level.
    """

    def __init__(self, env: System, **params) -> None:
        self.env = env
        self.n_components = env.n_components
        self.n_c_states = env.n_c_states
        self.n_c_actions = env.n_c_actions
        self.is_structural_dependence = params["is_structural_dependence"]
        self.gamma = params["discount_factor"]
        self.theta = params["estimation_accuracy"]
        self.max_iterations = params.get("max_iterations", 10000)
        self.max_structural_updates = params.get("max_structural_updates", 0)
        self.max_augmented_states = params.get("max_augmented_states", 100000)
        self.n_runs = params["n_runs"]
        self.n_interactions = params["n_interactions"]

        if not np.isfinite(self.gamma) or not 0 <= self.gamma < 1:
            raise ValueError("discount_factor must be finite and in [0, 1).")
        if not np.isfinite(self.theta) or self.theta <= 0:
            raise ValueError("estimation_accuracy must be finite and positive.")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive.")
        if self.max_structural_updates < 0:
            raise ValueError("max_structural_updates cannot be negative.")
        if self.max_augmented_states <= 0:
            raise ValueError("max_augmented_states must be positive.")
        if self.n_runs <= 0 or self.n_interactions <= 0:
            raise ValueError("n_runs and n_interactions must be positive.")

        self.action_space = create_action_space(self.n_components, self.n_c_actions)
        self.state_space = create_state_space(self.n_components, self.n_c_states)
        self.state_to_id = create_state_to_id(self.n_components, self.n_c_states)
        self.n_s_actions = len(self.action_space)
        self.uses_augmented_state = (
            self.is_structural_dependence and self.max_structural_updates > 0
        )
        self.initial_counters = tuple(0 for _ in range(self.n_components))

        if self.uses_augmented_state:
            counter_states = (self.max_structural_updates + 1) ** self.n_components
            upper_bound = len(self.state_space) * counter_states
            if upper_bound > self.max_augmented_states:
                raise ValueError(
                    "Augmented VI state space is too large: "
                    f"up to {upper_bound:,} states for "
                    f"{self.n_components} components and "
                    f"max_structural_updates={self.max_structural_updates:,}; "
                    f"max_augmented_states={self.max_augmented_states:,}. "
                    "Use a smaller system or reduce max_structural_updates."
                )
            counter_space = tuple(
                product(
                    range(self.max_structural_updates + 1),
                    repeat=self.n_components,
                )
            )
            self.augmented_state_space = [
                (tuple(int(x) for x in state), counters)
                for state in self.state_space
                for counters in counter_space
            ]
        else:
            self.n_s_states_base = len(self.state_space)
            self.augmented_state_space = [
                (tuple(int(x) for x in state), self.initial_counters)
                for state in self.state_space
            ]

        self.n_s_states = len(self.augmented_state_space)
        self.augmented_state_to_id = {
            augmented_state: idx
            for idx, augmented_state in enumerate(self.augmented_state_space)
        }
        self._component_transition_levels = self._build_component_transition_levels()

        self._transition_rows = None
        self._expected_rewards = None
        self._dense_transitions = None
        self.policy = None
        self.value_function = None
        self.iterations = 0

    def _build_component_transition_levels(self):
        levels_by_component = []
        for component in self.env.component:
            levels = [component.P_0.copy()]
            if self.uses_augmented_state:
                for _ in range(self.max_structural_updates):
                    levels.append(
                        update_transition_matrix(
                            levels[-1],
                            theta=self.env.theta[len(levels_by_component)],
                            delta_cap=self.env.delta_cap,
                            p_frag=self.env.p_frag[len(levels_by_component)],
                            gamma_min=self.env.gamma_min[len(levels_by_component)],
                            gamma_max=self.env.gamma_max[len(levels_by_component)],
                        )
                    )
            levels_by_component.append(levels)
        return levels_by_component

    @property
    def transitions(self):
        """Materialize the system transition tensor only for modest state spaces."""
        if self._transition_rows is None:
            return None
        if self._dense_transitions is None:
            n_entries = self.n_s_states * self.n_s_actions * self.n_s_states
            if n_entries > 20_000_000:
                return None
            transitions = np.zeros(
                (self.n_s_states, self.n_s_actions, self.n_s_states), dtype=float
            )
            for state_id, rows in enumerate(self._transition_rows):
                for action_id, transition in enumerate(rows):
                    if transition is None:
                        transitions[state_id, action_id, state_id] = 1.0
                    else:
                        next_ids, probabilities = transition
                        transitions[state_id, action_id, next_ids] = probabilities
            self._dense_transitions = transitions
        return self._dense_transitions

    def _gain_options(self, state, action):
        options = []
        for component_state, component_action in zip(state, action):
            if component_action == 0:
                options.append((0,))
            elif component_action == 1:
                options.append(tuple(range(int(component_state) + 1)))
            else:
                options.append((int(component_state),))
        return options

    def _next_structural_counters(self, counters, action):
        if not self.uses_augmented_state:
            return self.initial_counters

        maintained = [i for i, action_i in enumerate(action) if action_i > 0]
        replaced = {
            i for i, action_i in enumerate(action)
            if action_i == self.n_c_actions - 1
        }
        affected = compute_affected_components(self.env.disassembly_matrix, maintained)
        return tuple(
            0 if i in replaced
            else min(self.max_structural_updates, counters[i] + 1)
            if i in affected
            else counters[i]
            for i in range(self.n_components)
        )

    def _component_transition_matrices(self, action, next_counters):
        if self.uses_augmented_state:
            return [
                self._component_transition_levels[i][next_counters[i]]
                for i in range(self.n_components)
            ]

        matrices = [component.P_0.copy() for component in self.env.component]
        if self.is_structural_dependence:
            maintained = [i for i, action_i in enumerate(action) if action_i > 0]
            replaced = {
                i for i, action_i in enumerate(action)
                if action_i == self.n_c_actions - 1
            }
            affected = compute_affected_components(self.env.disassembly_matrix, maintained)
            for i in affected - replaced:
                matrices[i] = update_transition_matrix(
                    matrices[i],
                    theta=self.env.theta[i],
                    delta_cap=self.env.delta_cap,
                    p_frag=self.env.p_frag[i],
                    gamma_min=self.env.gamma_min[i],
                    gamma_max=self.env.gamma_max[i],
                )
        return matrices

    def _build_model(self):
        if self._transition_rows is not None:
            return

        transition_rows = []
        expected_rewards = np.full(
            (self.n_s_states, self.n_s_actions), -np.inf, dtype=float
        )

        for state_id, (state_tuple, counters) in enumerate(self.augmented_state_space):
            state = np.asarray(state_tuple, dtype=int)
            state_rows = []
            for action_id, action in enumerate(self.action_space):
                if check_wrong_action(
                    state, action, self.n_components, self.n_c_states
                ):
                    state_rows.append(None)
                    continue

                gain_options = self._gain_options(state, action)
                next_counters = self._next_structural_counters(counters, action)
                component_matrices = self._component_transition_matrices(
                    action, next_counters
                )

                total_reward = 0.0
                n_gains = 0
                for gain in product(*gain_options):
                    reward, _ = self.env.reward_function(state, action, gain)
                    total_reward += reward
                    n_gains += 1
                expected_rewards[state_id, action_id] = total_reward / n_gains

                component_probabilities = []
                for i, gains in enumerate(gain_options):
                    rows = [
                        component_matrices[i][int(state[i]) - gain, :]
                        for gain in gains
                    ]
                    component_probabilities.append(np.mean(rows, axis=0))

                supports = [
                    np.flatnonzero(probabilities > 0)
                    for probabilities in component_probabilities
                ]
                next_ids = []
                next_probabilities = []
                for next_state in product(*supports):
                    probability = float(
                        np.prod(
                            [
                                component_probabilities[i][next_state[i]]
                                for i in range(self.n_components)
                            ]
                        )
                    )
                    if probability > 0:
                        next_augmented_state = (
                            tuple(int(x) for x in next_state),
                            next_counters,
                        )
                        next_ids.append(
                            self.augmented_state_to_id[next_augmented_state]
                        )
                        next_probabilities.append(probability)

                probabilities = np.asarray(next_probabilities, dtype=float)
                probabilities /= probabilities.sum()
                state_rows.append((np.asarray(next_ids, dtype=int), probabilities))
            transition_rows.append(state_rows)

        self._transition_rows = transition_rows
        self._expected_rewards = expected_rewards

    def _action_values(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (self.n_s_states,):
            raise ValueError(
                f"values must have shape ({self.n_s_states},), got {values.shape}."
            )

        self._build_model()
        action_values = np.full(
            (self.n_s_states, self.n_s_actions), -np.inf, dtype=float
        )
        for state_id, rows in enumerate(self._transition_rows):
            for action_id, transition in enumerate(rows):
                if transition is None:
                    continue
                next_ids, probabilities = transition
                action_values[state_id, action_id] = (
                    self._expected_rewards[state_id, action_id]
                    + self.gamma * np.dot(probabilities, values[next_ids])
                )
        return action_values

    def _policy_key(self, state, counters):
        state_key = tuple(int(x) for x in state)
        if self.uses_augmented_state:
            return state_key, tuple(counters)
        return state_key

    def train(self, path_log: Path):
        path_log = Path(path_log)
        path_log = (
            path_log
            if self.is_structural_dependence
            else path_log.joinpath("no_structural")
        )
        path_log.mkdir(parents=True, exist_ok=True)

        starting_time = datetime.datetime.now()
        values = np.zeros(self.n_s_states, dtype=float)
        converged = False
        for iteration in range(1, self.max_iterations + 1):
            action_values = self._action_values(values)
            updated_values = np.max(action_values, axis=1)
            delta = float(np.max(np.abs(updated_values - values)))
            values = updated_values
            if delta <= self.theta:
                converged = True
                break

        if not converged:
            raise RuntimeError(
                f"Value iteration did not converge within {self.max_iterations} iterations."
            )

        action_values = self._action_values(values)
        best_actions = np.argmax(action_values, axis=1)
        policy = {
            self._policy_key(state, counters): self.action_space[action_id].copy()
            for (state, counters), action_id in zip(
                self.augmented_state_space, best_actions
            )
        }

        self.policy = policy
        self.value_function = values
        self.iterations = iteration
        training_time = datetime.datetime.now() - starting_time

        torch.save(policy, path_log / "policy.pt")
        torch.save(values.tolist(), path_log / "value_function.pt")
        torch.save(training_time, path_log / "training_time.pt")
        torch.save(iteration, path_log / "iterations.pt")
        print(
            f"Value iteration converged in {iteration} iterations "
            f"(delta={delta:.6g}, time={training_time})."
        )
        return policy

    def evaluate(self, env: System, path_log: Path):
        path_log = Path(path_log)
        path_log = (
            path_log
            if self.is_structural_dependence
            else path_log.joinpath("no_structural")
        )
        policy = torch.load(path_log / "policy.pt", weights_only=False)

        average_cost = np.zeros(self.n_runs, dtype=float)
        for run in range(self.n_runs):
            total_cost = 0.0
            counters = self.initial_counters
            env.reset()
            for _ in range(self.n_interactions):
                state = env.state
                key = self._policy_key(state, counters)
                action = np.asarray(policy[key], dtype=int)
                _, cost = env.perform_action(
                    action, is_structural_dependence=self.is_structural_dependence
                )
                counters = self._next_structural_counters(counters, action)
                total_cost += cost
            average_cost[run] = total_cost / self.n_interactions

        mean_cost_rate = float(np.mean(average_cost))
        std_cost_rate = float(np.std(average_cost))
        torch.save(mean_cost_rate, path_log / "cost_rate.pt")
        torch.save(std_cost_rate, path_log / "cost_rate_std.pt")
        torch.save(average_cost.tolist(), path_log / "evaluation_cost_rates.pt")
        return mean_cost_rate, std_cost_rate
