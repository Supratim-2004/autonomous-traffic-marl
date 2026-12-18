import random
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn


@dataclass
class NeighborStatePacket:
    sender_id: str
    active_phase: int
    elapsed_green_norm: float
    incoming_queue_norm: float
    outgoing_spillback: float


class DuelingDQN(nn.Module):
    def __init__(self, state_dim: int = 44, action_dim: int = 4):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feature(x)
        val = self.value_stream(feat)
        adv = self.advantage_stream(feat)
        return val + (adv - adv.mean(dim=-1, keepdim=True))


class PrioritizedReplayBuffer:
    def __init__(self, capacity: int = 30000, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.pos = 0

    def push(self, state, action, reward, next_state, done):
        max_prio = self.priorities.max() if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done)
        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int, beta: float = 0.4):
        n = len(self.buffer)
        prios = self.priorities[:n] ** self.alpha
        probs = prios / prios.sum()
        indices = np.random.choice(n, batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]

        weights = (n * probs[indices]) ** (-beta)
        weights /= weights.max()
        states, actions, rewards, next_states, dones = zip(*samples)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            indices,
            np.array(weights, dtype=np.float32),
        )

    def update_priorities(self, indices, errors):
        for idx, err in zip(indices, errors):
            self.priorities[idx] = abs(float(err)) + 1e-5

    def __len__(self):
        return len(self.buffer)


class BDISafetySupervisor:
    """Belief-Desire-Intention safety shield enforcing min/max green & emergency preemption."""
    def __init__(self, min_green: float = 10.0, max_green: float = 55.0):
        self.min_green = min_green
        self.max_green = max_green

    def filter_action(
        self,
        proposed_action: int,
        current_phase: int,
        elapsed_green: float,
        emergency_dirs: List[int],
    ) -> int:
        # Priority 1: Emergency vehicle preemption
        if any(emergency_dirs):
            em_dir = int(np.argmax(emergency_dirs))
            return em_dir

        # Priority 2: Enforce minimum green time before switching
        if proposed_action != current_phase and elapsed_green < self.min_green:
            return current_phase

        # Priority 3: Force phase rotation if max green exceeded
        if proposed_action == current_phase and elapsed_green >= self.max_green:
            return (current_phase + 1) % 4

        return proposed_action


class CooperativeIntersectionAgent:
    def __init__(self, tls_id: str, neighbors: Dict[str, str], model: DuelingDQN, device: torch.device):
        self.tls_id = tls_id
        self.neighbors = neighbors
        self.model = model
        self.device = device
        self.supervisor = BDISafetySupervisor()
        self.current_phase = 0
        self.elapsed_green = 0.0

    def build_observation(self, local_telemetry: Dict, packets: Dict[str, NeighborStatePacket]) -> np.ndarray:
        # 24 local features: 4 directions x 6 metrics (queue, wait, speed, flow, emergency, phase_one_hot)
        local_vec = np.array(local_telemetry["features"], dtype=np.float32)  # shape (24,)

        # 4 self-state features
        self_vec = np.array([
            self.current_phase / 3.0,
            min(self.elapsed_green / 60.0, 1.0),
            local_telemetry.get("total_queue_norm", 0.0),
            local_telemetry.get("max_wait_norm", 0.0),
        ], dtype=np.float32)

        # 16 neighbor features: 4 cardinal neighbors (N, E, S, W) x 4 packet fields
        neigh_vecs = []
        for direction in ["N", "E", "S", "W"]:
            nid = self.neighbors.get(direction)
            if nid and nid in packets:
                pkt = packets[nid]
                neigh_vecs.extend([
                    pkt.active_phase / 3.0,
                    pkt.elapsed_green_norm,
                    pkt.incoming_queue_norm,
                    pkt.outgoing_spillback,
                ])
            else:
                neigh_vecs.extend([0.0, 0.0, 0.0, 0.0])

        obs = np.concatenate([local_vec, self_vec, np.array(neigh_vecs, dtype=np.float32)])
        return obs  # exact shape (44,)

    def select_action(self, obs: np.ndarray, epsilon: float = 0.0, emergency_dirs: List[int] = None) -> int:
        if emergency_dirs is None:
            emergency_dirs = [0, 0, 0, 0]

        if random.random() < epsilon:
            raw_action = random.randint(0, 3)
        else:
            with torch.no_grad():
                state_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                q_vals = self.model(state_t)
                raw_action = int(torch.argmax(q_vals, dim=-1).item())

        return self.supervisor.filter_action(
            proposed_action=raw_action,
            current_phase=self.current_phase,
            elapsed_green=self.elapsed_green,
            emergency_dirs=emergency_dirs,
        )
