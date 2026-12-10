<h1 align="center">RL-NCS: Reinforcement Learning Based Data-Driven Approach for Nonuniform Compressed Sensing</h1>

<p align="center">
  <a href="https://ieeexplore.ieee.org/document/8918768"><img src="https://img.shields.io/badge/IEEE%20MLSP-2019-1f6feb.svg" alt="MLSP 2019"></a>
  <a href="https://arxiv.org/abs/2107.00838"><img src="https://img.shields.io/badge/arXiv-2107.00838-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT"></a>
</p>

<p align="center">Nazmul Karim, Alireza Zaeemzadeh, Nazanin Rahnavard · University of Central Florida</p>
<p align="center"><a href="https://ieeexplore.ieee.org/document/8918768">Paper (IEEE MLSP 2019)</a> · <a href="https://arxiv.org/abs/2107.00838">arXiv</a></p>

## TL;DR

RL-NCS adapts compressed sensing to time-varying signals. At each time step it predicts which coefficients form the **region of interest (ROI)** and gives those columns of the measurement matrix more sensing energy than the non-ROI columns, under a fixed total energy.

The ROI is predicted in one of two ways:
* an **LSTM** forecast;
* the **previous ROI**.

A **Q-network (DQN)** with replay memory learns, by exploration and exploitation, which predictor to use at each step. The Q-network and the LSTM are trained with a joint loss. Signals are recovered by ℓ1 minimisation.

The paper reports up to **8.75 dB** lower reconstruction error than uniform CS at M = 60 measurements (N = 200).

## Method

<p align="center"><img src="docs/assets/rlncs_method.svg" width="95%" alt="RL-NCS overview"></p>

## Results

The paper reports its results as plots, not tables (Sec. 5, Figs. 3-5):
* TNMSE versus transition probability `tp01`: RL-NCS outperforms uniform CS up to `tp01 ≤ 0.62`, and ROI coefficients are recovered more accurately than non-ROI ones.
* ROI recall and the action chosen by the agent: the agent picks the second action more often for rapidly varying signals.
* TNMSE versus the number of measurements M: a gain of up to 8.75 dB at M = 60.

Setup: N = 200, M = 60, SNR = 20 dB, total sensing energy = N. Because the paper has no table, none is reproduced here. See the paper's figures.

## Code

The implementation ships as `RL-NCS.zip`, a TensorFlow 1.x code base:

```
RL-NCS/
├── main.py                  entry point (train / play)
└── src/
    ├── Environment.py       compressed-sensing environment (signal model, non-uniform Φ, l1 recovery, reward)
    ├── drqn_agent.py        DRQN agent (training loop, epsilon-greedy policy)
    ├── networks/drqn.py     LSTM ROI predictor + Q-network
    ├── replay_memory.py     experience replay
    ├── config.py            hyper-parameters (CSConfig)
    └── Environment_DCT.py, Environment_omp.py, ...   variants (DCT basis, OMP recovery)
```

## Installation

The original environment is listed below. These steps were not re-run for this README.

```bash
conda create -n rlncs python=3.6.8
conda activate rlncs
pip install tensorflow==1.9.0 scipy==1.2.1 numpy==1.16.2 cvxpy==1.0.21
```

## Usage

```bash
unzip RL-NCS.zip && cd RL-NCS
# train the DRQN agent (hyper-parameters in src/config.py)
python main.py --network_type drqn --train True --steps 10000 --model_dir saved_session/net/
# evaluate a trained agent
python main.py --train False --net_path <path/to/checkpoint>
```

## Citation

```bibtex
@inproceedings{karim2019rlncs,
  author    = {Karim, Nazmul and Zaeemzadeh, Alireza and Rahnavard, Nazanin},
  title     = {RL-NCS: Reinforcement Learning Based Data-Driven Approach for Nonuniform Compressed Sensing},
  booktitle = {2019 IEEE 29th International Workshop on Machine Learning for Signal Processing (MLSP)},
  pages     = {1--6},
  year      = {2019},
  doi       = {10.1109/MLSP.2019.8918768}
}
```

## License

MIT, see [`LICENSE`](LICENSE).
