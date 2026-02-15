# Coin Flip Networks (CFN)

This repository contains the official implementation of the paper:

**Flipping Coins to Estimate Pseudocounts for Exploration in Reinforcement Learning**
Sam Lobel, Akhil Bagaria, George Konidaris (ICML 2023)

The code supports all experiments described in the paper and includes scripts for reproducing results and generating plots.

---

## Overview

Coin Flip Networks (CFN) estimate state visitation counts using random coin-flip labels and supervised learning. These pseudocounts are used to provide exploration bonuses for reinforcement learning agents in both discrete and continuous environments.

This repository supports experiments on:

* Visual GridWorld
* Atari (e.g., Montezuma’s Revenge)
* Continuous Control (e.g., Ant Umaze)
* D4RL benchmarks

---

## Setup Instructions (macOS / Homebrew)

### 1. Clone the Repository

```bash
git clone <repo-url>
cd <repo-name>
```

---

### 2. Install Python 3.9

```bash
brew install python@3.9
```

Verify:

```bash
python3.9 --version
```

---

### 3. Create and Activate Virtual Environment

```bash
python3.9 -m venv cfn_env
source cfn_env/bin/activate
```

---

### 4. Upgrade Build Tools

```bash
python -m pip install -U pip setuptools wheel
```

---

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Setup Instructions (Linux / Ubuntu)

Some dependencies may be required for MuJoCo and dm-control:

```bash
sudo apt-get install libxml2-dev libxslt-dev
```

Create and activate environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

Install JAX:

```bash
pip install --upgrade jax==0.3.15 jaxlib==0.3.15 \
-f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

Install remaining dependencies:

```bash
pip install -r requirements.txt
pip install -e .
pip install "gym[atari,mujoco]==0.23.1"
pip install --no-deps --ignore-requires-python \
git+https://github.com/camall3n/visgrid@6f7f3a6373e478dbc64e27a692d75f499e5870e0
```

---

## GPU Support (Optional)

To enable CUDA support for JAX, follow the official instructions:

[https://github.com/google/jax#instructions](https://github.com/google/jax#instructions)

---

## Running Experiments

### Visual GridWorld (CFN + Rainbow)

```bash
python bonus_based_exploration/train.py \
  --gin_files configs/gridworld_configs/rainbow_coinflip.gin \
  --base_dir dopamine_logs/gridworld/rainbow_coinflip/42/full_runs \
  --gin_bindings 'create_exploration_agent.debug_mode = True' \
  --gin_bindings 'GridWorldEnv.size = 42' \
  --sub_dir gridworld_coinflip_full_01__GridWorldEnv.size_42
```

---

## Core Implementation

The main Coin Flip Network bonus module is implemented in:

```
intrinsic_motivation/intrinsic_rewards.py
```

---

## Acknowledgements

This repository builds on code from:

* Bonus-Based Exploration (Google Research)
  [https://github.com/google-research/google-research/tree/master/bonus_based_exploration](https://github.com/google-research/google-research/tree/master/bonus_based_exploration)

* VisGrid
  [https://github.com/camall3n/visgrid](https://github.com/camall3n/visgrid)

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{Lobel2023Flipping,
title={Flipping Coins to Estimate Pseudocounts for Exploration in Reinforcement Learning},
author={Sam Lobel and Akhil Bagaria and George Konidaris},
booktitle={International Conference on Machine Learning},
year={2023},
}
```

