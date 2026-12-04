# Technical Report: Solving Multi-Agent Tennis via Actor-Critic Reinforcement Learning

## 1. Learning Algorithm

To solve the two-agent continuous-control Tennis environment, this project uses a Deep Deterministic Policy Gradient (DDPG) actor-critic architecture across both agents, where each agent has local and target `Actor` and `Critic` networks along with an `OUNoise` exploration process and a `ReplayBuffer` for storing experience tuples.

### Why Actor-Critic for Continuous Control?
* **Continuous Action Spaces:** Because each racket takes a 2-dimensional continuous action vector bounded in $[-1, 1]$, deterministic policy gradients allow the actor network to output continuous actions directly rather than discretizing the action space.
* **Off-Policy Sample Reuse:** Storing transitions $(s, a, r, s', d)$ in a replay buffer and sampling mini-batches allows the networks to repeatedly learn from early ball contacts and rallies as the policy develops.

### Core Algorithmic Mechanisms
1. **Experience Replay (`ReplayBuffer`):** Transitions are appended to a fixed-capacity `deque` (`BUFFER_SIZE = 100,000`) and sampled randomly in mini-batches of `256` transitions (`BATCH_SIZE = 256`) during updates.
2. **Soft Target Updates ($\tau$):** Target networks (`actor_target`, `critic_target`) are initialized to match the local networks (`tau = 1.0`) and then updated after learning steps via soft interpolation (`TAU = 5e-3`):
   $$\theta' \leftarrow \tau \theta + (1 - \tau)\theta'$$
   Targets are computed using:
   $$y_i = r_i + \gamma Q'\left(s'_{i}, \mu'(s'_{i})\right)(1 - d_i)$$
3. **Ornstein-Uhlenbeck Exploration Noise (`OUNoise`):** During training (`add_noise=True`), temporally correlated exploration noise ($\mu = 0.0$, $\theta = 0.15$, $\sigma = 0.2$) is scaled by `noise_scale` (starting at `1.0` and decaying by `0.9995` per `reset()` down to a minimum of `0.05`) and clipped to `[-1.0, 1.0]`. Noise is disabled during evaluation (`add_noise=False`).
4. **Periodic Warm-Up Updates & Gradient Clipping:** Learning begins only once the replay buffer reaches at least `1,000` transitions (`WARMUP_STEPS = 1000`), running `1` learning pass (`LEARN_NUM = 1`) every `2` environment steps (`LEARN_EVERY = 2`). Critic gradients are clipped to a max norm of `1.0` (`clip_grad_norm_(..., 1.0)`).

---

## 2. Model Architecture & Hyperparameters

### Neural Network Architecture
* **Actor Network (`Actor`):**
  * **Input layer:** `state_size` (`24` continuous state features per agent; 1D inputs are unsqueezed to batch dimension `1` in `forward`).
  * **Hidden Layer 1 (`fc1`):** `256` units (`fc1_units=256`), initialized uniformly in $[-1/\sqrt{\text{fan\_in}}, 1/\sqrt{\text{fan\_in}}]$, followed by ReLU activation.
  * **Hidden Layer 2 (`fc2`):** `128` units (`fc2_units=128`), initialized uniformly in $[-1/\sqrt{\text{fan\_in}}, 1/\sqrt{\text{fan\_in}}]$, followed by ReLU activation.
  * **Output Layer (`fc3`):** `action_size` (`2` continuous action units), initialized uniformly in $[-3\times 10^{-3}, 3\times 10^{-3}]$, followed by `torch.tanh` to bound outputs to $[-1, 1]$.
* **Critic Network (`Critic`):**
  * **State Path (`fc1`):** Maps `state_size` (`24`) to `256` units (`fc1_units=256`), initialized uniformly in $[-1/\sqrt{\text{fan\_in}}, 1/\sqrt{\text{fan\_in}}]$, followed by ReLU activation.
  * **Action Fusion & Hidden Layer 2 (`fc2`):** Concatenates the `256`-unit state representation with `action` (`torch.cat((xs, action), dim=1)`, size `256 + action_size`) and maps to `128` units (`fc2_units=128`), initialized uniformly in $[-1/\sqrt{\text{fan\_in}}, 1/\sqrt{\text{fan\_in}}]$, followed by ReLU activation.
  * **Output Layer (`fc3`):** Linear output of `1` unit estimating the Q-value, initialized uniformly in $[-3\times 10^{-3}, 3\times 10^{-3}]$. Critic gradients are clipped with `max_norm = 1.0` during updates.

### Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| Actor Hidden Units | `256`, `128` (`fc1_units`, `fc2_units`) | Fully connected hidden layer sizes in `Actor` |
| Critic Hidden Units | `256`, `128` (`fc1_units`, `fc2_units`) | Fully connected hidden layer sizes in `Critic` (actions concatenated after `fc1`) |
| Final Layer Weight Init | Uniform `[-3e-3, 3e-3]` | Output weight initialization for `Actor.fc3` and `Critic.fc3` |
| Replay Buffer Size (`BUFFER_SIZE`) | `100,000` (`1e5`) | Max transitions stored in `ReplayBuffer` |
| Batch Size (`BATCH_SIZE`) | `256` | Mini-batch size sampled in `learn()` |
| Discount Factor ($\gamma$, `GAMMA`) | `0.99` | Future reward discount factor |
| Soft Update Rate ($\tau$, `TAU`) | `5e-3` (`0.005`) | Target network soft-update factor |
| Actor Learning Rate (`LR_ACTOR`) | `1e-4` | Adam learning rate for `actor_local` |
| Critic Learning Rate (`LR_CRITIC`) | `1e-3` | Adam learning rate for `critic_local` |
| Weight Decay (`WEIGHT_DECAY`) | `0.0` | L2 regularization on Adam critic optimizer |
| Warm-Up Steps (`WARMUP_STEPS`) | `1,000` | Minimum buffer size before learning starts |
| Update Frequency (`LEARN_EVERY`) | `2` | Environment steps between learning calls |
| Updates per Step (`LEARN_NUM`) | `1` | Number of `learn()` passes when triggered |
| Noise Decay (`noise_decay`) | `0.9995` | Multiplicative decay applied on `reset()` |
| Minimum Noise Scale (`min_noise`) | `0.05` | Lower bound on `noise_scale` |
| OU Noise Parameters | `mu=0.0`, `theta=0.15`, `sigma=0.2` | Ornstein-Uhlenbeck process parameters |
| Gradient Clip Norm | `1.0` | Max norm for critic gradient clipping |
| Max Episode Steps (`max_t`) | `1,000` | Maximum steps per episode during training |

---

## 3. Training Results & Performance Analysis

### Training Progression
Training ran with `n_episodes=2000`, `max_t=1000`, and `target_score=0.5`:

* **Episodes 1 – 450:** The 100-episode rolling average stayed between `0.0000` and `0.0019` while the agent explored and accumulated positive hit rewards.
* **Episodes 500 – 800:** The 100-episode average rose from `0.0089` (episode 500) to `0.0393` (episode 600) and `0.1898` (episode 800), with a peak episode score of `2.6000` recorded by episode 800.
* **Episodes 800 – 1,510:** After steady progression (`0.2195` at episode 1,200; `0.2611` at episode 1,300; `0.3278` at episode 1,500), the environment was **solved at Episode 1,510** with a 100-episode average of **`0.5193`** in `4837.6s` (~80.6 minutes), reaching a peak episode score of **`2.7000`** before early stopping.

![Training Scores](figures_scores.png)

### Evaluation Observations
In 5 deterministic evaluation episodes (`add_noise=False`, `train_mode=False`) using `best_actor.pth`, the agent achieved strong rally scores on Episodes 1 and 2 (**`2.7000`** and **`2.6000`** max scores) and lower scores on Episodes 3–5 (**`0.2000`**, **`0.1000`**, and **`0.1000`**), showing strong sustained rallying once connected alongside sensitivity to initial episode states.

---

## 4. Ideas for Future Work

1. **Full Joint-State / Joint-Action Centralized Critic:** Passing combined states and actions across both agents into the critic (rather than per-agent inputs alone) can further reduce non-stationarity during multi-agent training.
2. **Prioritized Experience Replay (PER):** Weighting replay sampling by TD error can help surface rare high-reward rally transitions more often than uniform sampling.
3. **Alternative Algorithms (TD3 / SAC / MAPPO):** Testing clipped double Q-learning and delayed policy updates (TD3) or stochastic policies (SAC / MAPPO) could improve consistency across initial serves.
4. **Hyperparameter & Schedule Tuning:** Experimenting with `TAU`, `noise_decay`, `LEARN_EVERY`, and `WARMUP_STEPS` may reduce training time or improve stability near the `0.5` threshold.
