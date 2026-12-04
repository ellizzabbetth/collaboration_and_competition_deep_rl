# Multi-Agent Deep Reinforcement Learning: Collaborative Tennis

A PyTorch actor-critic implementation trained to solve the Unity ML-Agents **Tennis** environment, where two autonomous agents learn to cooperatively rally a ball over a net without letting it hit the ground or go out of bounds.

## Project Overview

In this two-agent continuous-control environment, two rackets bounce a ball back and forth over a net. While the agents play on opposite sides of the court, they are rewarded for keeping the rally going as long as possible:

* **Reward Structure:**
  * `+0.1` for each time an agent hits the ball over the net.
  * `-0.01` if an agent lets the ball hit the ground or hits the ball out of bounds.
* **Observation / State Space:** Each agent receives a `24`-dimensional continuous vector (`3` stacked frames of `8` variables) representing the position and velocity of the ball and its own racket.
* **Action Space:** Each agent outputs a `2`-dimensional continuous vector clipped to `[-1.0, 1.0]`, corresponding to movement toward/away from the net and jumping.
* **Solve Criterion:** An episode's score is taken as the **maximum** cumulative reward achieved across the two agents. The environment is considered solved when the agents achieve an average score of **`+0.50` or higher over 100 consecutive episodes**.

## Key Implementation Details

* **Networks (`model.py`):** `Actor` and `Critic` networks with hidden layers of `256` and `128` units (`ReLU` activations), uniform hidden initialization in `[-1 / sqrt(fan_in), 1 / sqrt(fan_in)]`, output weights initialized uniformly in `[-3e-3, 3e-3]`, and `tanh` action output on the actor.
* **Agent & Training (`agent.py`):** Off-policy actor-critic learning with a `ReplayBuffer` (`BUFFER_SIZE = 100,000`, `BATCH_SIZE = 256`), soft target updates (`TAU = 5e-3`), discount factor `GAMMA = 0.99`, Adam optimizers (`LR_ACTOR = 1e-4`, `LR_CRITIC = 1e-3`, `WEIGHT_DECAY = 0.0`), periodic updates (`WARMUP_STEPS = 1000`, `LEARN_EVERY = 2`, `LEARN_NUM = 1`), critic gradient clipping (`max_norm = 1.0`), and decaying Ornstein-Uhlenbeck exploration noise (`mu = 0.0`, `theta = 0.15`, `sigma = 0.2`, `noise_decay = 0.9995`, `min_noise = 0.05`).

## Repository Structure

```text
.
├── README.md                    # Project overview, setup, and usage guide
├── Report.md                    # Technical write-up of the algorithm, training results, and future work
├── Tennis.ipynb                 # Jupyter Notebook for training, plotting, and evaluating agents
├── model.py                     # PyTorch Actor and Critic neural network definitions
├── agent.py                     # Agent logic, OUNoise, ReplayBuffer, and training updates
├── figures_scores.png           # Training curve showing episode scores and 100-episode rolling average
└── weights/
    ├── checkpoint_actor.pth     # Actor weights saved at the episode the environment was solved
    ├── checkpoint_critic.pth    # Critic weights saved at the episode the environment was solved
    ├── best_actor.pth           # Actor weights from the highest-scoring checkpoint
    └── best_critic.pth          # Critic weights from the highest-scoring checkpoint
```

*(Adjust filenames if your notebook or modules use different names in your repository.)*

## Getting Started

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd <your-repository-name>
```

### 2. Set Up the Python Environment
Create and activate a Python virtual environment, then install the required dependencies:

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install torch numpy pandas matplotlib unityagents
```

### 3. Download the Unity Environment
Download the pre-built Unity Tennis environment matching your operating system and extract it into your repository directory:

* **Linux:** [Tennis_Linux.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis_Linux.zip)
* **macOS:** [Tennis.app.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis.app.zip)
* **Windows (32-bit):** [Tennis_Windows_x86.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis_Windows_x86.zip)
* **Windows (64-bit):** [Tennis_Windows_x86_64.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis_Windows_x86_64.zip)

Update the `file_name` path passed to `UnityEnvironment(...)` in your notebook or script to match your extracted environment executable.

## Usage

1. Launch Jupyter Notebook:
   ```bash
   jupyter notebook Tennis.ipynb
   ```
2. **Train from Scratch:** Run the training cell (`train_agent(...)` with `train_mode=True`). Training stops automatically once the 100-episode rolling average reaches `0.50`, saves checkpoints to `./weights/`, and generates `figures_scores.png`.
3. **Evaluate Saved Weights:** Run the evaluation cell with `train_mode=False` and `add_noise=False` to load `./weights/best_actor.pth` (or `./weights/checkpoint_actor.pth`) and test the trained policy.

## Results Summary

* **Episodes to Solve:** **1,510 episodes** (reaching a 100-episode rolling average of **`0.5193`**, surpassing the `0.50` target; total training time: `4837.6s` / ~80.6 minutes).
* **Peak Single-Episode Score:** **`2.7000`**
* **Deterministic Evaluation:** Across 5 evaluation episodes (`add_noise=False`) using `best_actor.pth`, the agents achieved max scores of `2.7000`, `2.6000`, `0.2000`, `0.1000`, and `0.1000`.

See [`Report.md`](Report.md) for full details on the learning algorithm, network architecture, hyperparameters, training curve, and future work.
