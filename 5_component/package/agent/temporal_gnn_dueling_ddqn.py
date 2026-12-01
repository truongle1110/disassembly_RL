import copy
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from collections import deque
from torch.optim.lr_scheduler import StepLR
from package.env.system import System
from package.agent.parent import Agent
from package.model.temporal_gnn_dueling_net import TemporalGraphDuelingNet
from package.buffer.temporal_uniform_buffer import TemporalUniformBuffer


class TemporalGnnDuelingDdqn(Agent):
    def __init__(self, n_components, n_c_actions, n_c_states, device, graph_adj, **param):
        super().__init__(n_components, n_c_actions, n_c_states, device, is_single_agent=True, **param)

        self.temporal_window = int(param['temporal_window'])

        p = (
            n_components,
            self.n_s_actions,
            n_c_states,
            graph_adj,
            param['graph_hidden_dim'],
            param['graph_layers'],
            self.temporal_window,
            param['shared_conf'],
            param['value_conf'],
            param['advantage_conf'],
            param.get('graph_dropout', 0.0),
        )
        self.q_net = TemporalGraphDuelingNet(*p).to(self.device)

        self.q_net_target = copy.deepcopy(self.q_net)
        self.q_net_target.eval()
        self.update_target_net()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=param['lr_start'])
        self.lr_scheduler = StepLR(self.optimizer, param['lr_step_size'], param['lr_decay_constant'])

        self.buffer = TemporalUniformBuffer(
            self.buffer_capacity,
            self.temporal_window,
            self.n_components,
            self.batch_size,
            is_action_index=True,
        )

    def _init_history(self, state):
        history = deque(maxlen=self.temporal_window)
        for _ in range(self.temporal_window):
            history.append(np.array(state, dtype=float))
        return history

    def _history_to_array(self, history):
        # [T, N]
        return np.stack(list(history), axis=0).astype(float)

    def choose_action(self, q_net, state_seq, epsilon: float):
        # state_seq: [T, N]
        current_state = state_seq[-1].astype(int)

        a_rand = np.random.uniform()
        if a_rand < epsilon:
            joint_action = []
            for s in current_state:
                if s == 0:
                    a = 0
                elif s == self.n_c_states - 1:
                    a = np.random.choice([0, self.n_c_actions - 1])
                else:
                    a = np.random.randint(self.n_c_actions)
                joint_action.append(a)
            return self.action_to_id[tuple(joint_action)]

        state_t = torch.FloatTensor(state_seq).unsqueeze(0).to(self.device)  # [1, T, N]
        q = torch.squeeze(q_net(state_t), dim=0).detach()
        state_id = self.state_to_id[tuple(current_state)]
        q = q + self.action_mask[state_id]
        return torch.argmax(q).cpu().numpy()

    def update_target_net(self):
        self.q_net_target.load_state_dict(self.q_net.state_dict())

    def update_policy(self, step):
        if len(self.buffer) > self.batch_size:
            batch_state, batch_action, batch_reward, batch_next_state = self.buffer.sample(self.device)
            # batch_state: [B, T, N]

            q = self.q_net(batch_state).gather(1, batch_action)

            # Mask by the latest state in the next sequence
            next_state_last = batch_next_state[:, -1, :]
            mask = [
                self.action_mask[self.state_to_id[tuple(s.cpu().numpy().astype(int))]]
                for s in next_state_last
            ]
            mask = torch.stack(mask, dim=0)

            q_next_online = self.q_net(batch_next_state).detach() + mask
            action_max = torch.argmax(q_next_online, 1).unsqueeze(1)

            q_next_target = self.q_net_target(batch_next_state) + mask
            q_target = batch_reward + self.gamma * q_next_target.gather(1, action_max)

            error = q - q_target.detach()
            loss = torch.sum(error ** 2) / self.batch_size

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=self.grad_norm_clip)
            self.optimizer.step()

            if self.lr_scheduler.get_last_lr()[-1] > self.lr_end:
                self.lr_scheduler.step()

            if step % self.target_update_freq == 0:
                self.update_target_net()

    def train(self, env: System, path_model, path_log):
        cost_holder = deque(maxlen=5000)
        list_cost_rate = []
        list_step = []

        path_model_ = path_model.joinpath('structural' if self.is_structural_dependence else 'no_structural')
        path_log_ = path_log if self.is_structural_dependence else path_log.joinpath('no_structural')
        path_model_.mkdir(parents=True, exist_ok=True)
        path_log_.mkdir(parents=True, exist_ok=True)

        starting_time = datetime.datetime.now()
        history = None

        for step in range(self.n_training_steps):
            if step % self.episode_len_train == 0:
                env.reset()
                history = self._init_history(env.state)

            epsilon = self.exploration_shudeler(step, self.epsilon_start, self.epsilon_end, self.epsilon_anneal_time)
            state_seq = self._history_to_array(history)
            action = self.choose_action(self.q_net, state_seq, epsilon)

            action_ = self.action_space[action]
            next_state, cost = env.perform_action(action_, self.is_structural_dependence)

            next_history = deque(history, maxlen=self.temporal_window)
            next_history.append(np.array(next_state, dtype=float))
            next_state_seq = self._history_to_array(next_history)

            self.buffer.push(
                state_seq,
                np.atleast_1d(action),
                np.atleast_1d(-cost / self.reward_normalization),
                next_state_seq,
            )

            history = next_history

            if step % self.policy_update_freq == 0:
                self.update_policy(step)

            cost_holder.append(cost)

            if step % self.log_freq == 0:
                cost_rate = sum(cost_holder) / len(cost_holder)
                list_step.append(step)
                list_cost_rate.append(cost_rate)
                self.save_policy(self.q_net, step, path_model_)

                current_lr = self.lr_scheduler.get_last_lr()[-1]
                print(f'Step: {step}, cost rate: {cost_rate: .2f}, lr: {current_lr}, epsilon: {epsilon: .4f}')

        ending_time = datetime.datetime.now()
        training_time = ending_time - starting_time
        print(f'Training time: {training_time}')

        torch.save(list_step, path_log_.joinpath('step.pt'))
        torch.save(list_cost_rate, path_log_.joinpath('cost_rate_train.pt'))
        torch.save(training_time, path_log_.joinpath('training_time.pt'))

        plt.plot(list_step, list_cost_rate)
        plt.show()

    def evaluate(self, env: System, path_model, path_log):
        path_log_ = path_log if self.is_structural_dependence else path_log.joinpath('no_structural')
        path_model_ = path_model.joinpath('structural' if self.is_structural_dependence else 'no_structural')
        log_step = torch.load(path_log_.joinpath('step.pt'))
        log_cost_rate = []
        self.q_net.eval()

        for step in log_step:
            self.q_net.load_state_dict(torch.load(path_model_.joinpath(f'policy_{step}.pt')))
            average_cost = np.zeros(self.n_runs)

            for i in range(self.n_runs):
                total_cost = 0.0
                env.reset()
                history = self._init_history(env.state)

                for _ in range(self.episode_len_eval):
                    state_seq = self._history_to_array(history)
                    action = self.choose_action(self.q_net, state_seq, 0.0)
                    action_ = self.action_space[action]
                    next_state, cost = env.perform_action(action_, is_structural_dependence=True)
                    total_cost += cost
                    history.append(np.array(next_state, dtype=float))

                average_cost[i] = total_cost / self.episode_len_eval

            mean_cost_rate = np.mean(average_cost)
            log_cost_rate.append(mean_cost_rate)
            print(f'step: {step}, cost_rate: {mean_cost_rate: .3f}')

        torch.save(log_cost_rate, path_log_.joinpath('cost_rate.pt'))

        plt.plot(log_step, log_cost_rate)
        plt.show()
