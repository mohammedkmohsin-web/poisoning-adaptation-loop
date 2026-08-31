"""
d3qn.py
Dueling Double DQN (D3QN) for flow classification framed as sequential decision making.

  state  s : standardized flow feature vector
  action a : 0 = benign, 1 = attack
  reward r : +1 correct; -1 false positive; -FN_PENALTY false negative (recall floor)

Optional CLASS-BALANCED replay: each minibatch is drawn half from attack transitions and
half from benign transitions, so the benign majority cannot dominate the updates. This is
essential for detecting stealthy low-volume attacks (e.g. slow-rate DoS). Buffers are
list-backed ring buffers for O(1) random access.
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DuelingQNet(nn.Module):
    def __init__(self, n_features, n_actions=2, hidden=(128, 128)):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(n_features, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
        )
        self.value = nn.Linear(hidden[1], 1)
        self.advantage = nn.Linear(hidden[1], n_actions)

    def forward(self, x):
        h = self.feature(x)
        v = self.value(h)
        a = self.advantage(h)
        return v + (a - a.mean(dim=1, keepdim=True))


class _Ring:
    """List-backed ring buffer with O(1) random access."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = []
        self.pos = 0

    def push(self, item):
        if len(self.data) < self.capacity:
            self.data.append(item)
        else:
            self.data[self.pos] = item
            self.pos = (self.pos + 1) % self.capacity

    def draw(self, k):
        n = len(self.data)
        return [self.data[random.randrange(n)] for _ in range(k)]

    def __len__(self):
        return len(self.data)


class ReplayBuffer:
    def __init__(self, capacity=100_000, balanced=False):
        self.balanced = balanced
        if balanced:
            self.pos = _Ring(capacity // 2)   # attack transitions
            self.neg = _Ring(capacity // 2)   # benign transitions
        else:
            self.buf = _Ring(capacity)

    def push(self, s, a, r, s2, done, y):
        item = (s, a, r, s2, done)
        if self.balanced:
            (self.pos if y == 1 else self.neg).push(item)
        else:
            self.buf.push(item)

    def sample(self, batch_size):
        if self.balanced:
            if len(self.pos) == 0:
                batch = self.neg.draw(batch_size)
            elif len(self.neg) == 0:
                batch = self.pos.draw(batch_size)
            else:
                half = batch_size // 2
                batch = self.pos.draw(half) + self.neg.draw(batch_size - half)
        else:
            batch = self.buf.draw(batch_size)
        s, a, r, s2, d = zip(*batch)
        return (np.asarray(s, dtype=np.float32), np.asarray(a, dtype=np.int64),
                np.asarray(r, dtype=np.float32), np.asarray(s2, dtype=np.float32),
                np.asarray(d, dtype=np.float32))

    def __len__(self):
        return (len(self.pos) + len(self.neg)) if self.balanced else len(self.buf)


class D3QNAgent:
    def __init__(self, n_features, n_actions=2, gamma=0.0, lr=1e-3,
                 batch_size=128, buffer_size=100_000, target_sync=500,
                 eps_start=1.0, eps_end=0.05, eps_decay=50_000,
                 balanced_replay=False, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.online = DuelingQNet(n_features, n_actions).to(self.device)
        self.target = DuelingQNet(n_features, n_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, balanced=balanced_replay)

        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync = target_sync
        self.n_actions = n_actions
        self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay
        self.step_count = 0

    def epsilon(self):
        frac = min(1.0, self.step_count / self.eps_decay)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state, greedy=False):
        if (not greedy) and random.random() < self.epsilon():
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online(s).argmax(dim=1).item())

    def store(self, s, a, r, s2, done, y):
        self.buffer.push(s, a, r, s2, done, y)

    def update(self):
        if len(self.buffer) < self.batch_size:
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        s = torch.as_tensor(s, device=self.device)
        a = torch.as_tensor(a, device=self.device).unsqueeze(1)
        r = torch.as_tensor(r, device=self.device).unsqueeze(1)
        s2 = torch.as_tensor(s2, device=self.device)
        d = torch.as_tensor(d, device=self.device).unsqueeze(1)

        q = self.online(s).gather(1, a)
        with torch.no_grad():
            next_a = self.online(s2).argmax(dim=1, keepdim=True)
            next_q = self.target(s2).gather(1, next_a)
            target = r + self.gamma * (1.0 - d) * next_q
        loss = F.smooth_l1_loss(q, target)

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self.step_count += 1
        if self.step_count % self.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())
