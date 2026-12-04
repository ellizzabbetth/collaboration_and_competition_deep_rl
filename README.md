# Dependencies

This is an amended version of the `python/` folder from the [ML-Agents repository](https://github.com/Unity-Technologies/ml-agents).  It has been edited to include a few additional pip packages needed for the Deep Reinforcement Learning Nanodegree program.


# Tennis: Collaboration and Competition (MADDPG)

Trains two agents to play tennis in the Unity ML-Agents Tennis environment using MADDPG, written in Python 3 and PyTorch.

# Environment
2 agents, each with a 24-dimensional continuous observation and 2 continuous actions in [-1, 1].
+0.1 reward for hitting the ball over the net, -0.01 for letting it hit the ground or go out of bounds.
Solved when the average over 100 consecutive episodes of the max score of the two agents is >= 0.5.
# Files
File	Purpose
Tennis.ipynb	Environment setup, networks, MADDPG agent, training loop, plot, and a cell to run the saved agents
checkpoint_actor_0.pth, checkpoint_actor_1.pth	Trained actor weights (agent 0 and 1)
checkpoint_critic_0.pth, checkpoint_critic_1.pth	Trained critic weights

(The .pth files are written by the training cell once the environment is solved. Add them to the submission.)

# Setup
Python 3 with torch, numpy, matplotlib.
Install the Udacity unityagents package (the python/ folder of the Deep RL Nanodegree repo): pip install ./python.
Download the Tennis build for your OS and set ENV_PATH in the environment cell of the notebook.
# Run
Train: run the notebook top to bottom. Weights are saved to the working directory when the target is reached.
Evaluate without training: run sections 1-2 (setup, environment), then section 9 (loads the .pth files, runs 5 episodes with no exploration noise), then section 10.
# Algorithm

MADDPG: one actor per agent (own observation -> action), and one centralized critic per agent (joint observations + joint actions -> Q). All agents share one replay buffer of joint transitions. Targets use each agent's own target actor. Exploration noise is Ornstein-Uhlenbeck.

Setting	Value
Actor / critic hidden layers	200 -> 150 (ReLU), tanh actor output
Buffer size / batch size	100,000 / 256
Gamma / tau	0.99 / 1e-3
Actor LR / critic LR	1e-4 / 1e-3
Critic gradient clip	1.0
OU noise	theta 0.15, sigma 0.2
Updates	every environment step, one batch per agent
# Results

Fill in after training: episodes needed to solve, final 100-episode average, and the score plot from section 8."# collaboration_and_competition_deep_rl" 
