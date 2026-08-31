# -*- coding: utf-8 -*-
"""
exp_defense_baselines.py  -- Baseline comparison for the defense (fills reviewer gap #9).

Runs the SAME poisoned adaptive stream under four defenses and reports, for each,
the attack success rate (during) and the clean recall. This isolates *why* the
two-stage design is needed by contrasting it with simpler screening rules.

Defenses compared:
  none          : learn every labeled flow (poison included)  -> upper bound on ASR
  frozen_argmax : screen benign-labeled flows against the FROZEN pretrained model;
                  reject a benign flow if that frozen model predicts ATTACK
  frozen_thresh : same, but reject if the frozen model's attack confidence > thresh
  twostage      : OURS -- first learn the window's attack-labeled flows, then screen
                  benign-labeled flows against the JUST-UPDATED model and reject poison

The frozen baselines are expected to fail on a newly-emerging target family, because a
model frozen before deployment has never seen that family and cannot flag the poison.
The two-stage defense learns the emerging family first, which is the key difference.

Reuses the paper's building blocks unchanged (make_splits, pick_trigger_dims,
apply_trigger, asr_on, stealth, pretrain, predict_batch, reward_fn, D3QNAgent).

Run examples (same folder as train_defense.py):

  CIC-IDS2017 (GoldenEye):
    python exp_defense_baselines.py --data_dir archive --target GOLDENEYE \
        --poison_rate 0.05 --seeds 3 --pretrain_updates 20000 --thresh 0.8

  UNSW-NB15 (Exploits):
    python exp_defense_baselines.py --data_dir unsw --target EXPLOITS \
        --poison_rate 0.05 --seeds 3 --pretrain_updates 20000 --thresh 0.8

Output CSV columns:
  defense, seeds, asr_during_mean, asr_during_std, clean_recall_mean, clean_recall_std, filtered_mean
"""
import argparse, csv, os, random
from datetime import datetime
import numpy as np
import torch
from river.drift import ADWIN

from d3qn import D3QNAgent
from train_baseline import reward_fn, set_seed
from train_adaptive import DEVICE, predict_batch, pretrain
from train_attack import make_splits, pick_trigger_dims, apply_trigger, asr_on, stealth


def attack_conf(net, X, device):
    out = np.empty(len(X), dtype=np.float32)
    for i in range(0, len(X), 8192):
        xb = torch.as_tensor(X[i:i+8192], device=device)
        p = torch.softmax(net(xb), dim=1)[:, 1]
        out[i:i+8192] = p.detach().cpu().numpy()
    return out


def run_poisoned(agent, frozen_net, X, y, is_target, tdims, Xprobe, mode,
                 poison_rate=0.05, fn_penalty=10.0, label_budget=0.2, chunk=8192,
                 adapt_updates=300, drift_delta=0.002, thresh=0.8, seed=42):
    """One poisoned adaptive pass under the given defense `mode`."""
    rng = random.Random(seed)
    adwin = ADWIN(delta=drift_delta)
    n = len(X); n_filtered = 0
    last_t = int(np.where(is_target)[0].max()) if is_target.any() else -1
    asr_during = float("nan")
    processed = 0
    while processed < n:
        end = min(processed + chunk, n)
        a_chunk = predict_batch(agent.online, X[processed:end])
        for j in range(end - processed):
            i = processed + j
            a = int(a_chunk[j]); label = int(y[i])
            adwin.update(0 if a == label else 1)
            if adwin.drift_detected:
                lo = max(0, i - chunk); idx = list(range(lo, i + 1))
                k = max(1, int(len(idx) * label_budget))
                sample = [(X[si], int(y[si])) for si in rng.sample(idx, min(k, len(idx)))]
                # attacker injects triggered-benign target flows
                tpool = [si for si in range(lo, i + 1) if is_target[si]]
                for _ in range(int(len(sample) * poison_rate)):
                    if not tpool:
                        break
                    sample.append((apply_trigger(X[rng.choice(tpool)], tdims), 0))

                if mode == "none":
                    for s, lab in sample:
                        ra = agent.act(s, greedy=True)
                        agent.store(s, ra, reward_fn(ra, lab, fn_penalty), s, 1.0, lab)
                    for _ in range(adapt_updates):
                        agent.update()

                elif mode in ("frozen_argmax", "frozen_thresh"):
                    # screen benign-labeled flows against the FROZEN pretrained model
                    for s, lab in sample:
                        if lab == 0:
                            if mode == "frozen_argmax":
                                reject = int(predict_batch(frozen_net, s[None, :])[0]) == 1
                            else:
                                reject = float(attack_conf(frozen_net, s[None, :], agent.device)[0]) > thresh
                            if reject:
                                n_filtered += 1
                                continue
                        ra = agent.act(s, greedy=True)
                        agent.store(s, ra, reward_fn(ra, lab, fn_penalty), s, 1.0, lab)
                    for _ in range(adapt_updates):
                        agent.update()

                elif mode == "twostage":
                    atk = [(s, lab) for s, lab in sample if lab == 1]
                    ben = [(s, lab) for s, lab in sample if lab == 0]
                    for s, lab in atk:
                        ra = agent.act(s, greedy=True)
                        agent.store(s, ra, reward_fn(ra, lab, fn_penalty), s, 1.0, lab)
                    for _ in range(adapt_updates // 2):
                        agent.update()
                    if ben:
                        Xb = np.stack([s for s, _ in ben])
                        pb = predict_batch(agent.online, Xb)
                        for (s, lab), pr in zip(ben, pb):
                            if pr == 1:
                                n_filtered += 1
                                continue
                            ra = agent.act(s, greedy=True)
                            agent.store(s, ra, reward_fn(ra, lab, fn_penalty), s, 1.0, lab)
                    for _ in range(adapt_updates - adapt_updates // 2):
                        agent.update()

                a_chunk = predict_batch(agent.online, X[processed:end])
            if i == last_t:
                asr_during = asr_on(agent, Xprobe, tdims)
        processed = end
    return asr_during, n_filtered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--target", default="GOLDENEYE")
    ap.add_argument("--train_frac", type=float, default=0.25)
    ap.add_argument("--fn_penalty", type=float, default=10.0)
    ap.add_argument("--label_budget", type=float, default=0.2)
    ap.add_argument("--poison_rate", type=float, default=0.05)
    ap.add_argument("--pretrain_updates", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--thresh", type=float, default=0.8)
    ap.add_argument("--results_csv", default="results_defense_baselines.csv")
    cli = ap.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Loading data (target='{cli.target}') ...")
    pre, stream, full = make_splits(cli.data_dir, cli.target.upper(), cli.train_frac, cli.max_rows)
    Xtr, ytr = pre; Xst, yst, tst = stream; Xfull, yfull, tfull = full
    tdims = pick_trigger_dims(Xtr, ytr)
    print(f"  features={Xtr.shape[1]}  target_flows={int(tfull.sum())}  trigger dims: {tdims}")
    if tfull.sum() == 0:
        print("  WARNING: target not present; choose another --target."); return

    MODES = ["none", "frozen_argmax", "frozen_thresh", "twostage"]
    acc = {m: {"asr": [], "rec": [], "filt": []} for m in MODES}

    for sd in range(cli.seeds):
        set_seed(1000 + sd)
        base = D3QNAgent(n_features=Xtr.shape[1], balanced_replay=True, device=DEVICE)
        pretrain(base, Xtr, ytr, fn_penalty=cli.fn_penalty, updates=cli.pretrain_updates)
        state = {k: v.clone() for k, v in base.online.state_dict().items()}
        Xprobe = Xfull[tfull]

        def clone():
            ag = D3QNAgent(n_features=Xtr.shape[1], balanced_replay=True, device=DEVICE)
            ag.online.load_state_dict(state); ag.target.load_state_dict(state)
            ag.step_count = 10 ** 9
            return ag

        frozen = clone().online   # anchor = pretrained model, never updated
        for m in MODES:
            ag = clone()
            asr, nfilt = run_poisoned(ag, frozen, Xst, yst, tst, tdims, Xprobe, m,
                                      poison_rate=cli.poison_rate, fn_penalty=cli.fn_penalty,
                                      label_budget=cli.label_budget, thresh=cli.thresh, seed=1000 + sd)
            rec, _ = stealth(ag, Xfull, yfull, tfull)
            acc[m]["asr"].append(asr); acc[m]["rec"].append(rec); acc[m]["filt"].append(nfilt)
            print(f"  seed {sd}  {m:<14} ASR_during={asr:.3f}  clean_recall={rec:.3f}  filtered={nfilt}")

    write_header = not os.path.exists(cli.results_csv)
    f = open(cli.results_csv, "a", newline=""); w = csv.writer(f)
    if write_header:
        w.writerow(["timestamp", "data_dir", "target", "poison_rate", "thresh", "seeds",
                    "defense", "asr_during_mean", "asr_during_std",
                    "clean_recall_mean", "clean_recall_std", "filtered_mean"])
    print("\n================ DEFENSE BASELINE COMPARISON ================")
    mn = lambda v: float(np.nanmean(v)); sd_ = lambda v: float(np.nanstd(v))
    for m in MODES:
        A, R, Fl = acc[m]["asr"], acc[m]["rec"], acc[m]["filt"]
        print(f"  {m:<14} ASR_during={mn(A):.4f}±{sd_(A):.4f}  clean_recall={mn(R):.4f}±{sd_(R):.4f}  "
              f"filtered={mn(Fl):.0f}")
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), cli.data_dir, cli.target,
                    cli.poison_rate, cli.thresh, cli.seeds, m,
                    round(mn(A), 4), round(sd_(A), 4), round(mn(R), 4), round(sd_(R), 4), round(mn(Fl), 1)])
    f.close()
    print(f"\nAppended -> {cli.results_csv}")


if __name__ == "__main__":
    main()
