# RL Algorithms Deep-Dive: PPO & MADDPG

This document details the exact PyTorch architectures, buffers, objectives, hyperparameters, and implementation specifics for both reinforcement learning algorithms in this repository:

- **Independent PPO (`Algorithms/PPO/`)**
- **MADDPG (`Algorithms/MADDPG/`)**

All tensor shapes, parameter counts, formulas, and caveats below are verified directly against the source code and the committed PyTorch checkpoint archives.

---

## 1. Shared Input Representation

Although `ChainReactionEnvironment.observe()` constructs a `(5, 5, 48)` stacked history dictionary with an `action_mask`, **both PPO and MADDPG bypass `observe()` completely** and consume `env.board` directly:

- Raw NumPy state: `(5, 5, 8)` (current 5×5 board across 8 binary channels; see [`environment.md`](environment.md#31-single-frame-board-tensor-selfboard-shape-5-5-8)).
- Batched PyTorch input: `(B, 5, 5, 8)` → permuted in every `forward()` via `T.permute(state, (0, 3, 1, 2))` into channels-first `(B, 8, 5, 5)`.
- Shared spatial stem across all four networks (PPO Actor/Critic, MADDPG Actor/Critic):
  `nn.Conv2d(in_channels=8, out_channels=4, kernel_size=3, stride=1, padding='valid')` → `(B, 4, 3, 3)` → `nn.Flatten()` → `(B, 36)` *(note: no non-linearity is applied between `conv1` and `fc1`)*.
- Action masking is **not** applied to output logits or probabilities in either algorithm.

---

## 2. Independent Proximal Policy Optimization (PPO)

Source folder: [`Algorithms/PPO/`](../Algorithms/PPO/)

### 2.1 Multi-Agent Paradigm

Implemented as **Independent PPO (IPPO)**: a single `Agent` wrapper (`agent.py`) owns two completely independent actor–critic pairs and two separate on-policy rollout buffers:
- Player 1 (`'P1'`): `actor1`, `critic1`, `memory1`
- Player 2 (`'P2'`): `actor2`, `critic2`, `memory2`

Each player treats the other as part of the environment and updates its own parameters independently.

### 2.2 Network Architectures (`Algorithms/PPO/network.py`)

#### PPO `ActorNetwork` — **8,445 trainable parameters**

| Layer | PyTorch Module | Input Shape | Output Shape | Parameters |
| :--- | :--- | :--- | :--- | :---: |
| Permute | `T.permute(state, (0, 3, 1, 2))` | `(B, 5, 5, 8)` | `(B, 8, 5, 5)` | 0 |
| `conv1` | `Conv2d(8, 4, kernel_size=3, stride=1, padding='valid')` | `(B, 8, 5, 5)` | `(B, 4, 3, 3)` | 292 (`288w + 4b`) |
| `flatten` | `Flatten()` | `(B, 4, 3, 3)` | `(B, 36)` | 0 |
| `fc1` + `relu` | `Linear(36, 64)` → `ReLU` | `(B, 36)` | `(B, 64)` | 2,368 (`2304w + 64b`) |
| `fc2` + `relu` | `Linear(64, 64)` → `ReLU` | `(B, 64)` | `(B, 64)` | 4,160 (`4096w + 64b`) |
| `pi` + `soft` | `Linear(64, 25)` → `Softmax(dim=-1)` | `(B, 64)` | `(B, 25)` | 1,625 (`1600w + 25b`) |
| Distribution | `Categorical(probs)` | `(B, 25)` | `Categorical` | 0 |

- Optimizer: `optim.Adam(self.parameters(), lr=alpha)`
- Checkpoint path: `checkpoints/<P1|P2>/actor_torch_ppo`

#### PPO `CriticNetwork` — **6,885 trainable parameters**

| Layer | PyTorch Module | Input Shape | Output Shape | Parameters |
| :--- | :--- | :--- | :--- | :---: |
| Permute | `T.permute(state, (0, 3, 1, 2))` | `(B, 5, 5, 8)` | `(B, 8, 5, 5)` | 0 |
| `conv1` | `Conv2d(8, 4, kernel_size=3, stride=1, padding='valid')` | `(B, 8, 5, 5)` | `(B, 4, 3, 3)` | 292 (`288w + 4b`) |
| `flatten` | `Flatten()` | `(B, 4, 3, 3)` | `(B, 36)` | 0 |
| `fc1` + `relu` | `Linear(36, 64)` → `ReLU` | `(B, 36)` | `(B, 64)` | 2,368 (`2304w + 64b`) |
| `fc2` + `relu` | `Linear(64, 64)` → `ReLU` | `(B, 64)` | `(B, 64)` | 4,160 (`4096w + 64b`) |
| `q` | `Linear(64, 1)` | `(B, 64)` | `(B, 1)` | 65 (`64w + 1b`) |

- Optimizer: `optim.Adam(self.parameters(), lr=alpha)`
- Checkpoint path: `checkpoints/<P1|P2>/critic_torch_ppo`

### 2.3 Rollout Buffer (`Algorithms/PPO/buffer.py`)

`PPOMemory(batch_size)` stores six Python lists per agent: `states`, `actions`, `probs` (actually scalar **log-probabilities** $\log \pi_{\text{old}}(a_t \mid s_t)$), `vals` ($V(s_t)$), `rewards`, and `dones`.

- `generate_batches()` shuffles indices `0 .. len(states)-1` uniformly and chunks them into mini-batches of size `batch_size` (64).
- `clear_memory()` empties all six lists immediately after each `learn(agent_idx)` call.

### 2.4 Advantage Estimation & Loss Function (`Algorithms/PPO/agent.py`)

Inside `Agent.learn(agent_idx)`, the loop runs `n_epochs` times:

1. **Generalized Advantage Estimation (GAE):**
   For $t \in \{0, \dots, T-2\}$:
   $$A_t = \sum_{k=t}^{T-2} (\gamma \lambda)^{k-t} \left( r_k + \gamma V(s_{k+1})(1 - d_k) - V(s_k) \right)$$
   - The final index $t = T - 1$ remains $A_{T-1} = 0$.
   - Advantages are **not** normalized to zero mean / unit variance.
   - Note: The GAE double-loop runs inside `for _ in range(self.n_epochs):` (recomputing identical advantages on every epoch).

2. **Clipped Surrogate Actor Loss:**
   $$r_t(\theta) = \frac{\exp(\log \pi_\theta(a_t \mid s_t))}{\exp(\log \pi_{\text{old}}(a_t \mid s_t))}$$
   $$L^{\text{CLIP}}(\theta) = -\frac{1}{|B|} \sum_{t \in B} \min\!\left( r_t(\theta) A_t,\; \operatorname{clip}\!\left(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\right) A_t \right)$$

3. **Critic Value Loss:**
   $$R_t = A_t + V_{\text{old}}(s_t), \qquad L^{V}(\phi) = \frac{1}{|B|} \sum_{t \in B} \left(R_t - V_\phi(s_t)\right)^2$$

4. **Combined Objective & Step:**
   $$L_{\text{total}} = L^{\text{CLIP}}(\theta) + 0.5 \, L^{V}(\phi)$$
   - **No entropy regularization bonus** is included.
   - Both actor and critic optimizers are zeroed, backpropagated jointly from `total_loss.backward()`, and stepped together.

### 2.5 PPO Hyperparameters (Code-Verified)

| Parameter | Default (`PPO/agent.py`) | Value Used (`PPO/train.py`) | Role |
| :--- | :---: | :---: | :--- |
| `gamma` ($\gamma$) | `0.99` | `0.99` | Discount factor |
| `gae_lambda` ($\lambda$) | `0.95` | `0.95` | GAE trace decay |
| `policy_clip` ($\epsilon$) | `0.2` | `0.2` | PPO surrogate clip range `[0.8, 1.2]` |
| `alpha` (Adam LR) | `0.0003` | **`0.5`** | Actor & critic learning rate *(note: very large override in `train.py`!)* |
| `batch_size` | `64` | `64` | Mini-batch size for `PPOMemory` |
| `n_epochs` | `10` | **`4`** | Optimization epochs per rollout |
| `N` (learn interval) | — | `50` | Global step modulo trigger (`n_steps % 50 == 0` → P1; `== 1` → P2) |
| `n_games` | — | `1000` | Total training episodes |
| `fc1_dims`, `fc2_dims` | `64, 64` | `64, 64` | Hidden MLP widths |
| Save cadence | — | Every `100` episodes | `if i % 100 == 0: agent.save_models()` |

### 2.6 PPO Training Quirks Impacting Learning

1. **Asymmetric random-move schedule & stale trajectory logging:** In `train.py`, `P1` plays random moves on 90% of all 1,000 episodes (`if i % 10 and i < 1000`), while `P2` plays random moves on 90% of the first 100 episodes (`if i % 10 and i < 100`). During random-move steps, `action, prob, val` are **not** updated, yet `agent.remember(observation, action, prob, val, reward, done, ...)` still logs the stale `action, prob, val` from an earlier non-random turn.
2. **Off-by-one `done` flag:** `agent.remember(..., done, ...)` executes before `done = any(env.terminations.values())` is refreshed for the current step, so terminal transitions are stored with `done = False`.
3. **High Adam learning rate (`alpha = 0.5`):** With `lr=0.5`, Adam updates are aggressive; saved critic checkpoints exhibit large weight magnitudes (up to `443.07` for P1 and `151.05` for P2).

---

## 3. Multi-Agent Deep Deterministic Policy Gradient (MADDPG)

Source folder: [`Algorithms/MADDPG/`](../Algorithms/MADDPG/)

### 3.1 Intended Multi-Agent Paradigm

Designed around **Centralized Training with Decentralized Execution (CTDE)** for 2 agents (`P0` corresponding to `P1`, and `P1` corresponding to `P2`):
- Each agent maintains **4 networks**: online `actor`, `target_actor`, online `critic`, `target_critic`.
- Transitions are collected into a shared off-policy `MultiAgentReplayBuffer`.
- Target networks are initialized via hard copy (`tau = 1`) and updated via Polyak averaging ($\theta' \leftarrow \tau \theta + (1 - \tau)\theta'$) with $\tau = 0.01$.

### 3.2 Network Architectures (`Algorithms/MADDPG/networks.py`)

#### MADDPG `ActorNetwork` — **4,285 trainable parameters**

| Layer | PyTorch Module | Input Shape | Output Shape | Parameters |
| :--- | :--- | :--- | :--- | :---: |
| Permute | `T.permute(state, (0, 3, 1, 2))` | `(B, 5, 5, 8)` | `(B, 8, 5, 5)` | 0 |
| `conv1` | `Conv2d(8, 4, kernel_size=3, stride=1, padding='valid')` | `(B, 8, 5, 5)` | `(B, 4, 3, 3)` | 292 (`288w + 4b`) |
| `flatten` | `Flatten()` | `(B, 4, 3, 3)` | `(B, 36)` | 0 |
| `fc1` + `F.relu` | `Linear(36, 64)` → `ReLU` | `(B, 36)` | `(B, 64)` | 2,368 (`2304w + 64b`) |
| `pi` + `softmax` | `Linear(64, 25)` → `T.softmax(..., dim=1)` | `(B, 64)` | `(B, 25)` | 1,625 (`1600w + 25b`) |

- Note: `fc2_dims=64` is accepted by `__init__` but **unused** — MADDPG's actor has only **one** hidden linear layer (unlike PPO's two-layer actor).
- Optimizer: `optim.Adam(self.parameters(), lr=alpha)` (`alpha = 0.01`)
- Checkpoints: `checkpoints/P{0,1}_actor` and `checkpoints/P{0,1}_target_actor`

#### MADDPG `CriticNetwork` — **6,885 trainable parameters**

| Layer | PyTorch Module | Input Shape | Output Shape | Parameters |
| :--- | :--- | :--- | :--- | :---: |
| Permute | `T.permute(state, (0, 3, 1, 2))` | `(B, 5, 5, 8)` | `(B, 8, 5, 5)` | 0 |
| `conv1` | `Conv2d(8, 4, kernel_size=3, stride=1, padding='valid')` | `(B, 8, 5, 5)` | `(B, 4, 3, 3)` | 292 (`288w + 4b`) |
| `flatten` | `Flatten()` | `(B, 4, 3, 3)` | `(B, 36)` | 0 |
| `fc1` + `F.relu` | `Linear(36, fc1_dims=64)` → `ReLU` | `(B, 36)` | `(B, 64)` | 2,368 (`2304w + 64b`) |
| `fc2` + `F.relu` | `Linear(64, 64)` → `ReLU` | `(B, 64)` | `(B, 64)` | 4,160 (`4096w + 64b`) |
| `q` | `Linear(64, 1)` | `(B, 64)` | `(B, 1)` | 65 (`64w + 1b`) |

- Note: `fc2_dims` argument is accepted in `__init__` but `self.fc2` and `self.q` hardcode `64`.
- Optimizer: `optim.Adam(self.parameters(), lr=beta)` (`beta = 0.01`)
- Checkpoints: `checkpoints/P{0,1}_critic` and `checkpoints/P{0,1}_target_critic`

### 3.3 Replay Buffer (`Algorithms/MADDPG/buffer.py`)

`MultiAgentReplayBuffer(max_size=100000, critic_dims=(5,5,8), actor_dims=[obs, obs], n_actions=25, n_agents=2, batch_size=1024)` pre-allocates NumPy arrays:
- Shared critic arrays: `state_memory`, `new_state_memory` of shape `(100000, 5, 5, 8)` (`float32`), `reward_memory` of shape `(100000, 2)`, `terminal_memory` of shape `(100000,)` (`bool`).
- Per-agent actor arrays: `actor_state_memory[i]`, `actor_new_state_memory[i]` of shape `(100000, 5, 5, 8)` (`float32`), and `actor_action_memory[i]` of shape `(100000, 25)`.
- Sampling: uniform without replacement (`np.random.choice(max_mem, 1024, replace=False)`) once `mem_cntr >= 1024`.

### 3.4 Learning Updates & Polyak Averaging (`Algorithms/MADDPG/maddpg.py`, `agent.py`)

Triggered every 100 steps (`total_steps % 100 == 0`) when `not evaluate` and `memory.ready()`:

1. **Target & Current Policy Actions:**
   - Computes `new_pi = agent.target_actor(actor_new_states[i])` and `pi = agent.actor(actor_states[i])` for both agents and concatenates along `dim=0`.
2. **Critic Update (for each agent $i \in \{0, 1\}$):**
   $$y_i = \overline{r}_i + \gamma \, Q'_i(s', a') \qquad \text{where } \overline{r}_i = \operatorname{mean}(\text{rewards}[:, i])$$
   $$L_{\text{critic}, i} = \operatorname{MSE}\!\left(y_i,\, Q_i(s, a)\right)$$
3. **Actor Update:**
   $$L_{\text{actor}, i} = -\operatorname{mean}\!\left(Q_i(s, \mu)\right)$$
4. **Target Soft Update (`Agent.update_network_parameters`):**
   $$\theta' \leftarrow \tau \theta + (1 - \tau)\theta', \qquad \phi' \leftarrow \tau \phi + (1 - \tau)\phi' \qquad (\tau = 0.01)$$

### 3.5 MADDPG Hyperparameters (Code-Verified)

| Parameter | `MADDPG.__init__` | `Agent.__init__` (Effective!) | `MADDPG/train.py` | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `alpha` (actor LR) | `0.01` | `0.01` | `0.01` | Forwarded to `Agent` |
| `beta` (critic LR) | `0.01` | `0.01` | `0.01` | Forwarded to `Agent` |
| `gamma` ($\gamma$) | `0.99` *(ignored)* | **`0.95`** | — | `MADDPG.__init__` does **not** forward `gamma` to `Agent` |
| `tau` ($\tau$) | `0.01` *(ignored)* | **`0.01`** | — | Not forwarded, happens to match default |
| `fc1`, `fc2` | `64, 64` *(ignored)* | **`64, 64`** | `64, 64` | Not forwarded, happens to match defaults |
| Replay `max_size` | — | — | `100,000` | Circular buffer capacity |
| `batch_size` | — | — | `1024` | Replay sample batch size |
| Learn frequency | — | — | Every `100` steps | `total_steps % 100 == 0 and not evaluate` |
| `N_GAMES` / `MAX_STEPS` | — | — | `10,000` / `10,000` | Episode count & per-episode step cap |
| `evaluate` flag | — | — | **`True`** | Committed in eval mode — skips `learn()`! |

### 3.6 Critical Implementation Gaps Discovered in MADDPG

Forensic inspection of both the code and the saved checkpoints reveals **five major deviations** from canonical MADDPG that explain the saved weights and flat training curve:

1. **Critic ignores `action` → Zero gradient to Actors (`MADDPG/networks.py:25–33`):**
   ```python
   # Line 13 comment: "#do make sure that action is also channel to the convolution layer"
   def forward(self, state, action):
       state = T.permute(state, (0, 3, 1, 2))
       x = self.conv1(state)
       ...
       return q  # `action` is never referenced!
   ```
   Because `CriticNetwork.forward(states, mu)` does not depend on `mu`, `actor_loss = -T.mean(agent.critic.forward(states, mu).flatten())` has **zero gradient** with respect to `agent.actor`'s parameters.
   - **Empirical proof from checkpoints:** Both `P0_actor` and `P1_actor` weights lie strictly in `[-0.1665, +0.1665]` ($\approx \pm 1/\sqrt{36}$, PyTorch's default uniform initialization for `Linear(36, 64)`), and differ from `target_actor` by at most `1.5e-7` (float32 rounding from `0.01w + 0.99w`). Meanwhile, `P0_critic` and `P1_critic` actively learned (`[-1.41, +2.34]` and `[-0.84, +2.21]`).

2. **Scalar additive noise has zero exploration effect (`MADDPG/agent.py:29–33`):**
   ```python
   actions = self.actor.forward(state)   # shape (1, 25)
   noise = T.rand(1).to(self.actor.device)  # single scalar!
   action = actions + noise
   return np.argmax(action.detach().cpu().numpy())
   ```
   Adding the same scalar constant $c$ to all 25 entries leaves $\arg\max_a (\pi(a) + c) \equiv \arg\max_a \pi(a)$ strictly invariant. Once the random-move schedule in `train.py` stops, MADDPG becomes 100% deterministic — explaining the perfectly flat 175-step plateau in `Algorithms/MADDPG/plots/plots.png`!

3. **Row-slicing broadcast bug in `MultiAgentReplayBuffer.store_transition` (`MADDPG/train.py:92`, `buffer.py:48–50`):**
   `train.py` passes `obs` (a single `(5, 5, 8)` board array) as `raw_obs` rather than `[obs, obs]`. Indexing `raw_obs[agent_idx]` extracts row `0` or row `1` (shape `(5, 8)`), which NumPy silently broadcasts across all 5 rows of `(5, 5, 8)`. Similarly, integer actions `[a0, a1]` are broadcast into all 25 slots of `actor_action_memory`.

4. **Batch-averaged reward & unmasked terminals (`MADDPG/maddpg.py:80–83`):**
   - `target = rewards[:, agent_idx].mean() + agent.gamma * critic_value_` replaces per-transition rewards with a single batch mean scalar.
   - Terminal value masking (`#critic_value_[dones[0]] = 0.0`) is commented out.

5. **Action concatenation axis (`MADDPG/maddpg.py:69–71`):**
   `new_actions`, `mu`, and `old_actions` are concatenated along `dim=0` (`(2048, 25)`) rather than `dim=1` (`(1024, 50)`). This currently does not crash only because `CriticNetwork.forward` ignores its `action` argument.

---

## 4. Side-by-Side Comparison: Canonical Theory vs. Actual Implementation

| Aspect | PPO (`Algorithms/PPO/`) | MADDPG (`Algorithms/MADDPG/`) |
| :--- | :--- | :--- |
| **Learning Paradigm** | On-policy Independent PPO (2 separate actor–critic pairs) | Off-policy CTDE Actor–Critic (2 online + 2 target pairs) |
| **Input to Networks** | Raw `env.board` `(5, 5, 8)` (no history, no action mask) | Raw `env.board` `(5, 5, 8)` (no history, no action mask) |
| **Actor Layers & Params** | `Conv2d(8→4, 3×3) → FC(36→64) → FC(64→64) → FC(64→25) → Softmax → Categorical` (**8,445**) | `Conv2d(8→4, 3×3) → FC(36→64) → FC(64→25) → Softmax` (**4,285**) |
| **Critic Layers & Params** | `Conv2d(8→4, 3×3) → FC(36→64) → FC(64→64) → FC(64→1)` (**6,885**) | `Conv2d(8→4, 3×3) → FC(36→64) → FC(64→64) → FC(64→1)` (**6,885**) |
| **Buffer** | `PPOMemory`, cleared every 50 global steps, `batch_size=64` | `MultiAgentReplayBuffer`, `max_size=100,000`, `batch_size=1024` |
| **Exploration Mechanism** | Stochastic `Categorical.sample()` + `i % 10` random-move episodes | Scalar `T.rand(1)` (no-op under `argmax`) + `i % 10` random-move episodes |
| **Target Networks** | None | Hard copy (`tau=1`), Polyak soft update (`tau=0.01`) |
| **Critic Conditioning** | State-only $V(s)$ (as expected for PPO) | State-only $Q(s)$ — `action` argument unused (breaks actor gradients) |
| **Loss Function** | Clipped surrogate (`clip=0.2`) + `0.5 * MSE(V)` (no entropy bonus) | Critic MSE (batch-mean reward, no done mask) + Actor `-mean(Q)` |
| **Effective Training Status** | Actors & critics actively updated (`lr=0.5`); checkpoints diverged from init | Critics updated (`lr=0.01`); actors remained at random init weights |
