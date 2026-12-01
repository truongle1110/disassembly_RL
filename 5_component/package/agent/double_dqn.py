import copy
import torch
import torch.nn as nn
import torch.optim as optim

from torch.optim.lr_scheduler import StepLR
from package.env.system import System
from package.agent.parent import Agent
from package.model.mpl import Mlp
from package.buffer.uniform_buffer import UniformBuffer


class DoubleDqn(Agent):
    def __init__(self, n_components, n_c_actions, n_c_states, device, **param):
        super().__init__(n_components, n_c_actions, n_c_states, device, is_single_agent=True, **param)

        net_conf = param["net_conf"]
        self.q_net = Mlp(self.n_components, self.n_s_actions, net_conf).to(self.device)
        self.q_net_target = copy.deepcopy(self.q_net)

        self.q_net_target.eval()
        self.update_target_net()

        lr_start = param["lr_start"]
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr_start)
        self.lr_scheduler = StepLR(self.optimizer, param["lr_step_size"], param["lr_decay_constant"])

        self.buffer = UniformBuffer(self.buffer_capacity, self.n_components, self.batch_size, is_action_index=True)

    def update_target_net(self):
        self.q_net_target.load_state_dict(self.q_net.state_dict())

    def update_policy(self, step):
        if len(self.buffer) > self.batch_size:
            batch_state, batch_action, batch_reward, batch_next_state = self.buffer.sample(self.device)

            q = self.q_net(batch_state).gather(1, batch_action)

            mask = [self.action_mask[self.state_to_id[tuple(s.cpu().numpy().astype(int))]] for s in batch_next_state]
            mask = torch.stack(mask, dim=0)

            q_next_online = self.q_net(batch_next_state).detach() + mask
            action_max = torch.argmax(q_next_online, dim=1, keepdim=True)

            q_next_target = self.q_net_target(batch_next_state) + mask
            q_target = batch_reward + self.gamma * q_next_target.gather(1, action_max)

            loss = torch.sum((q - q_target.detach()) ** 2) / self.batch_size

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=self.grad_norm_clip)
            self.optimizer.step()

            if self.lr_scheduler.get_last_lr()[-1] > self.lr_end:
                self.lr_scheduler.step()

            if step % self.target_update_freq == 0:
                self.update_target_net()

    def train(self, env: System, path_model, path_log):
        self.train_(self.q_net, self.buffer, self.lr_scheduler, env, path_model, path_log)

    def evaluate(self, env: System, path_model, path_log):
        self.evaluate_(self.q_net, env, path_model, path_log)
