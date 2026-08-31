# Poisoning the Adaptation Loop

Code and result files for the paper:

> **Poisoning the Adaptation Loop: Realizable Data-Poisoning Attacks and Resilient Online Learning for Drift-Adaptive Deep Reinforcement Learning Network Intrusion Detection**
> Mohammed K. Al-swaiedi and Mohammed Hameed Naser.

This repository reproduces the attack, the defense, and all experiments reported in the paper. A drift-adaptive deep reinforcement learning (D3QN) network intrusion detector is attacked through its **online adaptation loop** by a realistic adversary that controls only protocol-compliant traffic, and is then protected by a **two-stage resilient adaptation** defense.

---

## Overview

- **Detector.** A dueling double deep Q-network (D3QN) that classifies each network flow as benign or attack, adapts online to concept drift (ADWIN), and uses class-balanced experience replay with a false-negative-weighted reward.
- **Attack.** A realizable data-poisoning attack that plants a backdoor during adaptation using traffic alone, with no access to the model, the reward, the replay buffer, or the labels. A poisoning rate as low as 1% is already sufficient.
- **Defense.** A two-stage update inside each adaptation window: learn the emerging attack-labeled flows first, then screen the benign-labeled flows against the updated model and reject the poisoned ones.
- **Datasets.** CIC-IDS2017 and UNSW-NB15 (see *Data* below; the raw datasets are **not** included here).

---

## Repository layout

```
.
├── data_pipeline.py            # loads and preprocesses CIC-IDS2017 and UNSW-NB15
├── d3qn.py                     # dueling double DQN agent + class-balanced replay
├── train_baseline.py           # Phase 1: clean detector
├── train_adaptive.py           # Phase 2: drift adaptation (ADWIN)
├── train_attack.py             # Phase 3: realizable backdoor poisoning
├── train_defense.py            # Phase 4: two-stage resilient defense
├── exp_poison_sweep.py         # sensitivity to the poisoning rate
├── exp_threshold_sweep.py      # sensitivity to the defense screening threshold
├── exp_defense_baselines.py    # comparison against baseline defenses
├── make_figures.py             # regenerates the figures
├── results/                    # result CSVs used in the paper (real experiment outputs)
├── figures/                    # figures (PDF + PNG)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

Python 3.12 is recommended. A CUDA-capable GPU is optional but speeds up training.

```bash
git clone https://github.com/USERNAME/poisoning-adaptation-loop.git
cd poisoning-adaptation-loop
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Data

The datasets are publicly available and are **not redistributed** in this repository. Download them from the original providers and place them under a local `data/` folder:

- **CIC-IDS2017** — Canadian Institute for Cybersecurity: https://www.unb.ca/cic/datasets/ids-2017.html
- **UNSW-NB15** — Australian Centre for Cyber Security: https://research.unsw.edu.au/projects/unsw-nb15-dataset

Set the data paths as expected by `data_pipeline.py` (see the `--data_dir` arguments in the scripts). For CIC-IDS2017, place the CSV flow files in an `archive/` folder; for UNSW-NB15, place the training and testing CSVs in an `unsw/` folder.

---

## Reproducing the experiments

Each script accepts `--data_dir` (dataset folder), `--target` (attack family), `--seeds`, and `--pretrain_updates`. Results are appended to a CSV.

```bash
# Phase 1-4 (main pipeline), example on CIC-IDS2017
python train_baseline.py  --data_dir archive
python train_adaptive.py  --data_dir archive
python train_attack.py    --data_dir archive --target GOLDENEYE --seeds 3
python train_defense.py   --data_dir archive --target GOLDENEYE --seeds 3

# Sensitivity to the poisoning rate (Fig. 6)
python exp_poison_sweep.py --data_dir archive --target GOLDENEYE --rates 0.01 0.02 0.03 0.05 0.10 --seeds 3
python exp_poison_sweep.py --data_dir unsw    --target EXPLOITS  --rates 0.01 0.02 0.03 0.05 0.10 --seeds 3

# Sensitivity to the defense threshold (Fig. 7)
python exp_threshold_sweep.py --data_dir archive --target GOLDENEYE --thresholds 0.3 0.5 0.7 0.9 --seeds 3
python exp_threshold_sweep.py --data_dir unsw    --target EXPLOITS  --thresholds 0.3 0.5 0.7 0.9 --seeds 3

# Comparison against baseline defenses (Fig. 8)
python exp_defense_baselines.py --data_dir archive --target GOLDENEYE --seeds 3
python exp_defense_baselines.py --data_dir unsw    --target EXPLOITS  --seeds 3
```

The `results/` folder already contains the exact CSV outputs used to produce the tables and figures in the paper. Run `make_figures.py` to regenerate the figures from these results.

---

## Notes on reproducibility

- All reported numbers are means over three random seeds; standard deviations are reported where they matter.
- The attack and the defense are evaluated in separate experiment sets, so a given quantity may differ by a few points between sections; each value is reported from its own runs.
- Hyperparameters (network, optimizer, replay buffer, ADWIN, label budget, poisoning rate, trigger) are listed in the paper.

---

## License

The code in this repository is released under the MIT License (see `LICENSE`). The datasets are subject to the licenses of their original providers.
