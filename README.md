# FrozenLake Q-Learning (4x4)

Simple Q-learning agent for OpenAI Gymnasium's FrozenLake-v1 (4x4 map).

## What this is
A minimal implementation of a Q-learning agent in `reinforcement_learning/rl.py`. The agent learns a policy for the 4x4 FrozenLake environment (slippery by default off in code) using a tabular Q-table.

## Requirements
- Python 3.8+
- numpy
- gymnasium

Install quickly:
```sh
python -m venv .venv
source .venv/bin/activate
pip install numpy gymnasium
```

## Run
From the repository root:
```sh
python reinforcement_learning/rl.py
```
This starts training for the configured number of episodes and prints periodic progress (episode, epsilon, win rate).

## Key settings
Located in `RLModel.__init__`:
- learning_rate (alpha) — default 0.8
- gamma (discount) — default 0.95
- epsilon, epsilon_decay, epsilon_min — exploration schedule
- episodes — training episodes (default 5000)

The Q-table shape is (n_states, n_actions) and initialized to zeros.

## Notes
- The implementation uses the Gymnasium API (`env.reset()` -> (state, info); `env.step()` -> (next_state, reward, terminated, truncated, info)).
- Training prints win rate using a counter of successes; adjust logging frequency or metrics as needed.
- Consider enabling stochastic environment (`is_slippery=True`) to test robustness.

## Improvements / Next steps
- Add a CLI or config file to tune hyperparameters without editing source.
- Save/load Q-table to persist training.
- Add evaluation runs (no exploration) to measure learned policy.

## License
Add a LICENSE file for the intended license before publishing.