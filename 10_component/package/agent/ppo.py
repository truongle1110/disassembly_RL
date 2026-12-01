import datetime
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.distributions import Categorical
from torch.optim.lr_scheduler import StepLR

from package.agent.parent import Agent
from package.env.system import System
from package.model.mpl import Mlp


@dataclass
class _PpoRollout:
    states: list
    actions: list
    rewards: list
    dones: list
    log_probs: list
    values: list
    next_values: list


class _ActorCritic(nn.Module):
    def __init__(self, n_inputs, n_outputs, policy_conf, value_conf):
        super().__init__()
        self.policy_net = Mlp(n_inputs, n_outputs, policy_conf)
        self.value_net = Mlp(n_inputs, 1, value_conf)

    def forward(self, x):
        logits = self.policy_net(x)
        value = torch.squeeze(self.value_net(x), dim=-1)
        return logits, value


class Ppo(Agent):
    def __init__(self, n_components, n_c_actions, n_c_states, device, **param):
        super().__init__(n_components, n_c_actions, n_c_states, device, is_single_agent=True, **param)

        self.ppo_rollout_steps = param["ppo_rollout_steps"]
        self.ppo_epochs = param["ppo_epochs"]
        self.ppo_mini_batch_size = param["ppo_mini_batch_size"]
        self.ppo_clip_epsilon = param["ppo_clip_epsilon"]
        self.ppo_value_loss_coef = param["ppo_value_loss_coef"]
        self.ppo_entropy_coef = param["ppo_entropy_coef"]
        self.gae_lambda = param["gae_lambda"]

        policy_conf = param["policy_conf"]
        value_conf = param["value_conf"]
        self.model = _ActorCritic(self.n_components, self.n_s_actions, policy_conf, value_conf).to(self.device)

        lr_start = param["lr_start"]
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr_start, eps=1e-5)
        self.lr_scheduler = StepLR(self.optimizer, param["lr_step_size"], param["lr_decay_constant"])

    def update_target_net(self):
        return None

    def _normalize_state_batch(self, state_batch):
        state_tensor = torch.FloatTensor(np.asarray(state_batch, dtype=np.float32)).to(self.device)
        return state_tensor / max(self.n_c_states - 1, 1)

    def _state_masks(self, state_batch):
        if self.use_precomputed_single_action_mask:
            state_ids = [self.state_to_id[tuple(np.asarray(state, dtype=int))] for state in state_batch]
            return self.action_mask[state_ids]
        masks = [self._get_single_agent_mask(state) for state in state_batch]
        return torch.stack(masks, dim=0)

    def _select_action(self, state):
        state_tensor = self._normalize_state_batch([state])
        logits, value = self.model(state_tensor)
        mask = self._state_masks([state])
        dist = Categorical(logits=logits + mask)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.squeeze(0).item())

    def _select_greedy_action(self, state):
        state_tensor = self._normalize_state_batch([state])
        logits, _ = self.model(state_tensor)
        mask = self._state_masks([state])
        return int(torch.argmax(logits + mask, dim=-1).item())

    def _estimate_value(self, state):
        with torch.no_grad():
            state_tensor = self._normalize_state_batch([state])
            _, value = self.model(state_tensor)
            return float(value.squeeze(0).item())

    def _compute_gae(self, rollout: _PpoRollout):
        rewards = torch.tensor(rollout.rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(rollout.dones, dtype=torch.float32, device=self.device)
        values = torch.tensor(rollout.values, dtype=torch.float32, device=self.device)
        next_values = torch.tensor(rollout.next_values, dtype=torch.float32, device=self.device)

        advantages = torch.zeros_like(rewards)
        gae = torch.zeros((), dtype=torch.float32, device=self.device)
        for idx in reversed(range(len(rewards))):
            mask = 1.0 - dones[idx]
            delta = rewards[idx] + self.gamma * next_values[idx] * mask - values[idx]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[idx] = gae

        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return advantages, returns

    def _update_policy(self, rollout: _PpoRollout):
        if len(rollout.states) == 0:
            return

        raw_states = np.asarray(rollout.states, dtype=int)
        states = self._normalize_state_batch(raw_states)
        actions = torch.tensor(rollout.actions, dtype=torch.long, device=self.device)
        old_log_probs = torch.tensor(rollout.log_probs, dtype=torch.float32, device=self.device)
        advantages, returns = self._compute_gae(rollout)

        batch_size = states.shape[0]
        mini_batch_size = min(self.ppo_mini_batch_size, batch_size)

        for _ in range(self.ppo_epochs):
            permutation = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, mini_batch_size):
                indices = permutation[start:start + mini_batch_size]

                batch_states = states[indices]
                batch_raw_states = raw_states[indices.cpu().numpy()]
                batch_actions = actions[indices]
                batch_old_log_probs = old_log_probs[indices]
                batch_advantages = advantages[indices]
                batch_returns = returns[indices]

                logits, values = self.model(batch_states)
                mask = self._state_masks(batch_raw_states)
                dist = Categorical(logits=logits + mask)

                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surrogate_1 = ratio * batch_advantages
                surrogate_2 = torch.clamp(
                    ratio,
                    1.0 - self.ppo_clip_epsilon,
                    1.0 + self.ppo_clip_epsilon,
                ) * batch_advantages

                policy_loss = -torch.min(surrogate_1, surrogate_2).mean()
                value_loss = 0.5 * torch.mean((batch_returns - values) ** 2)
                loss = policy_loss + self.ppo_value_loss_coef * value_loss - self.ppo_entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_norm_clip)
                self.optimizer.step()

        if self.lr_scheduler.get_last_lr()[-1] > self.lr_end:
            self.lr_scheduler.step()

    def train(self, env: System, path_model: Path, path_log: Path):
        cost_holder = deque(maxlen=5000)
        list_cost_rate = []
        list_step = []

        path_model_ = path_model.joinpath("structural" if self.is_structural_dependence else "no_structural")
        path_log_ = path_log if self.is_structural_dependence else path_log.joinpath("no_structural")
        path_model_.mkdir(parents=True, exist_ok=True)
        path_log_.mkdir(parents=True, exist_ok=True)

        rollout = _PpoRollout(states=[], actions=[], rewards=[], dones=[], log_probs=[], values=[], next_values=[])

        starting_time = datetime.datetime.now()

        for step in range(self.n_training_steps):
            if step % self.episode_len_train == 0:
                env.reset()

            state = env.state.copy()
            action, log_prob, value = self._select_action(state)
            action_ = self.action_space[action]
            next_state, cost = env.perform_action(action_, self.is_structural_dependence)

            reward = -cost / self.reward_normalization
            done = (step + 1) % self.episode_len_train == 0
            next_value = 0.0 if done else self._estimate_value(next_state)

            rollout.states.append(state)
            rollout.actions.append(action)
            rollout.rewards.append(reward)
            rollout.dones.append(done)
            rollout.log_probs.append(log_prob)
            rollout.values.append(value)
            rollout.next_values.append(next_value)

            cost_holder.append(cost)

            if len(rollout.states) >= self.ppo_rollout_steps or done:
                self._update_policy(rollout)
                rollout = _PpoRollout(
                    states=[],
                    actions=[],
                    rewards=[],
                    dones=[],
                    log_probs=[],
                    values=[],
                    next_values=[],
                )

            if step % self.log_freq == 0:
                cost_rate = sum(cost_holder) / len(cost_holder)
                list_step.append(step)
                list_cost_rate.append(cost_rate)
                Agent.save_policy(self.model, step, path_model_)

                current_lr = self.lr_scheduler.get_last_lr()[-1]
                print(f"Step: {step}, cost rate: {cost_rate: .2f}, lr: {current_lr}, epsilon: 0.0000")

        if len(rollout.states) > 0:
            self._update_policy(rollout)

        ending_time = datetime.datetime.now()
        training_time = ending_time - starting_time
        print(f"Training time: {training_time}")

        torch.save(list_step, path_log_.joinpath("step.pt"))
        torch.save(list_cost_rate, path_log_.joinpath("cost_rate_train.pt"))
        torch.save(training_time, path_log_.joinpath("training_time.pt"))

    def evaluate(self, env: System, path_model: Path, path_log: Path):
        path_log_ = path_log if self.is_structural_dependence else path_log.joinpath("no_structural")
        path_model_ = path_model.joinpath("structural" if self.is_structural_dependence else "no_structural")
        log_step = torch.load(path_log_.joinpath("step.pt"), weights_only=False)
        log_cost_rate = []
        self.model.eval()

        for step in log_step:
            self.model.load_state_dict(torch.load(path_model_.joinpath(f"policy_{step}.pt"), weights_only=False))
            average_cost = np.zeros(self.n_runs)
            for i in range(self.n_runs):
                total_cost = 0.0
                env.reset()
                for _ in range(self.episode_len_eval):
                    state = env.state
                    action = self._select_greedy_action(state)
                    action_ = self.action_space[action]
                    _, cost = env.perform_action(action_, is_structural_dependence=True)
                    total_cost += cost

                average_cost[i] = total_cost / self.episode_len_eval

            mean_cost_rate = np.mean(average_cost)
            log_cost_rate.append(mean_cost_rate)
            print(f"step: {step}, cost_rate: {mean_cost_rate: .3f}")

        torch.save(log_cost_rate, path_log_.joinpath("cost_rate.pt"))
