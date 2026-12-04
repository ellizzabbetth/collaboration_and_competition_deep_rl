import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from unityagents import UnityEnvironment

from multi_agent import MultiAgent

# Uncomment if needed when using newer protobuf versions without downgrading:
# os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# Update file_name if your workspace uses a different path, e.g. "/data/Tennis_Linux_NoVis/Tennis"
env = UnityEnvironment(file_name="Tennis_Windows_x86_64/Tennis.exe")

# Get the default brain
brain_name = env.brain_names[0]
brain = env.brains[brain_name]

# Reset the environment in training mode
env_info = env.reset(train_mode=True)[brain_name]

# Number of agents
num_agents = len(env_info.agents)
print("Number of agents:", num_agents)

# Size of each action
action_size = brain.vector_action_space_size
print("Size of each action:", action_size)

# Examine the state space
states = env_info.vector_observations
state_size = states.shape[1]
print("There are {} agents. Each observes a state with length: {}".format(states.shape[0], state_size))
print("The state for the first agent looks like:", states[0])

max_num_episodes = 5000
episode_scores = []

agents = MultiAgent(num_agents, state_size, action_size, random_seed=1)

print("Starting training loop...")

for episode in range(1, max_num_episodes + 1):
    env_info = env.reset(train_mode=True)[brain_name]
    agents.reset()
    states = env_info.vector_observations
    scores = np.zeros(num_agents)

    while True:
        actions = agents.act(states)
        env_info = env.step(actions)[brain_name]
        next_states = env_info.vector_observations
        rewards = env_info.rewards
        dones = env_info.local_done

        agents.step(states, actions, rewards, next_states, dones)

        scores += rewards
        states = next_states

        if np.any(dones):
            break

    max_score = float(np.max(scores))
    episode_scores.append(max_score)
    window_scores = episode_scores[-100:]
    mean_last_100 = float(np.mean(window_scores))

    print(
        "Episode {}\tScore: {:.2f}\tMean ({} ep): {:.2f}".format(
            episode, max_score, len(window_scores), mean_last_100
        )
    )

    if len(episode_scores) >= 100 and mean_last_100 >= 0.5:
        for idx, agent in enumerate(agents.agents):
            torch.save(agent.actor_local.state_dict(), f"weights_agent_{idx}_actor.pth")
            torch.save(agent.critic_local.state_dict(), f"weights_agent_{idx}_critic.pth")
        print(f"\nEnvironment solved in {episode} episodes! Mean score: {mean_last_100:.2f}")
        break

# Plot scores and save to image file
fig, ax = plt.subplots()
ax.plot(np.arange(1, len(episode_scores) + 1), episode_scores)
ax.set_ylabel("Score")
ax.set_xlabel("Episode")
ax.set_title("Training Scores")
fig.savefig("scores.jpg", bbox_inches="tight")
plt.show()

# Close the environment when finished
env.close()