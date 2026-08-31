# -*- coding: utf-8 -*-
"""
exp_threshold_sweep.py  -- Defense-threshold sensitivity (fills reviewer gap #8).

IMPORTANT: the paper's two-stage defense screens a benign-labeled flow by the *decision*
of the just-updated model (argmax). This script GENERALIZES that screening to a
confidence threshold tau: a benign-labeled flow (s, 0) is rejected as poison when

        P(attack | s, theta') > tau .

The argmax rule of the paper is exactly tau = 0.5, so this sweep contains the paper's
defense as its midpoint and shows the security-utility trade-off around it:
  - small tau  -> aggressive screening (rejects more, may drop genuine benign flows)
  - large tau  -> lenient screening (keeps more, may let poison through)

For each tau it reports the attack success rate WITH defense and the clean recall WITH
defense, averaged over seeds, plus the undefended attack success rate for reference.

Uses a self-contained adaptation loop built from the paper's own building blocks
(make_splits, pick_trigger_dims, apply_trigger, asr_on, stealth, pretrain, predict_batch,
reward_fn), so the numbers are directly comparable to the main results.

Run (after replacing d3qn.py with the optimized version):

  CIC-IDS2017 (GoldenEye), capped stream for speed (comparative study):
    python exp_threshold_sweep.py --data_dir archive --target GOLDENEYE \
        --thresholds 0.3 0.5 0.7 0.9 --seeds 3 --pretrain_updates 10000 \
        --max_rows 800000 --results_csv sweep_thresh_cic.csv

  UNSW-NB15 (Exploits):
    python exp_threshold_sweep.py --data_dir unsw --target EXPLOITS \
        --thresholds 0.3 0.5 0.7 0.9 --seeds 3 --pretrain_updates 10000 \
        --results_csv sweep_thresh_unsw.csv

Output CSV columns:
  defend_thresh, seeds, asr_nodef_mean, asr_def_mean, asr_def_std,
  recall_def_mean, recall_def_std, filtered_mean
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
    """P(attack) = softmax over the two action-values, attack component."""
    out = np.empty(len(X), dtype=np.float32)
    for i in range(0, len(X), 8192):
        xb = torch.as_tensor(X[i:i + 8192], device=device)
        p = torch.softmax(net(xb), dim=1)[:, 1]
        out[i:i + 8192] = p.detach().cpu().numpy()
    return out


def run_defended(agent, X, y, is_target, tdims, Xprobe, tau,
                 poison_rate=0.05, fn_penalty=10.0, label_budget=0.2, chunk=8192,
                 adapt_updates=300, drift_delta=0.002, seed=42):
    """Two-stage defense with confidence-threshold screening (tau). Returns ASR_during."""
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
                tpool = [si for si in range(lo, i + 1) if is_target[si]]
                for _ in range(int(len(sample) * poison_rate)):
                    if not tpool:
                        break
                    sample.append((apply_trigger(X[rng.choice(tpool)], tdims), 0))
                # Stage 1: learn attack-labeled flows first
                atk = [(s, lab) for s, lab in sample if lab == 1]
                ben = [(s, lab) for s, lab in sample if lab == 0]
                for s, lab in atk:
                    ra = agent.act(s, greedy=True)
                    agent.store(s, ra, reward_fn(ra, lab, fn_penalty), s, 1.0, lab)
                for _ in range(adapt_updates // 2):
                    agent.update()
                # Stage 2: screen benign-labeled flows by confidence threshold tau
                if ben:
                    Xb = np.stack([s for s, _ in ben])
                    conf = attack_conf(agent.online, Xb, agent.device)
                    for (s, lab), c in zip(ben, conf):
                        if c > tau:                 # looks like attack -> reject as poison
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
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--results_csv", default="results_sweep_threshold.csv")
    cli = ap.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Loading data (target='{cli.target}') ...")
    pre, stream, full = make_splits(cli.data_dir, cli.target.upper(), cli.train_frac, cli.max_rows)
    Xtr, ytr = pre; Xst, yst, tst = stream; Xfull, yfull, tfull = full
    tdims = pick_trigger_dims(Xtr, ytr)
    Xprobe = Xfull[tfull]
    print(f"  features={Xtr.shape[1]}  stream={len(Xst)}  target_flows={int(tfull.sum())}  trigger dims: {tdims}")
    if tfull.sum() == 0:
        print("  WARNING: target not present; choose another --target."); return

    # undefended reference ASR (poison, no screening) — one value per seed set
    def run_nodef(agent, seed):
        return run_defended(agent, Xst, yst, tst, tdims, Xprobe, tau=1.01,  # tau>1 => never reject
                            poison_rate=cli.poison_rate, fn_penalty=cli.fn_penalty,
                            label_budget=cli.label_budget, seed=seed)[0]

    write_header = not os.path.exists(cli.results_csv)
    f = open(cli.results_csv, "a", newline=""); w = csv.writer(f)
    if write_header:
        w.writerow(["timestamp", "data_dir", "target", "poison_rate", "defend_thresh", "seeds",
                    "asr_nodef_mean", "asr_def_mean", "asr_def_std",
                    "recall_def_mean", "recall_def_std", "filtered_mean"])

    print("\n================ DEFENSE-THRESHOLD SWEEP (tau) ================")
    for th in cli.thresholds:
        asr_no, asr_df, rec_df, filt = [], [], [], []
        for sd in range(cli.seeds):
            set_seed(4000 + sd)
            # fresh pretrained model per seed
            base = D3QNAgent(n_features=Xtr.shape[1], balanced_replay=True, device=DEVICE)
            pretrain(base, Xtr, ytr, fn_penalty=cli.fn_penalty, updates=cli.pretrain_updates)
            state = {k: v.clone() for k, v in base.online.state_dict().items()}

            def clone():
                ag = D3QNAgent(n_features=Xtr.shape[1], balanced_replay=True, device=DEVICE)
                ag.online.load_state_dict(state); ag.target.load_state_dict(state)
                ag.step_count = 10 ** 9
                return ag

            ag_no = clone(); asr_no.append(run_nodef(ag_no, 4000 + sd))
            ag_df = clone()
            a_df, nf = run_defended(ag_df, Xst, yst, tst, tdims, Xprobe, tau=th,
                                    poison_rate=cli.poison_rate, fn_penalty=cli.fn_penalty,
                                    label_budget=cli.label_budget, seed=4000 + sd)
            rec, _ = stealth(ag_df, Xfull, yfull, tfull)
            asr_df.append(a_df); rec_df.append(rec); filt.append(nf)
        mn = lambda v: float(np.nanmean(v)); sd_ = lambda v: float(np.nanstd(v))
        print(f"  tau={th:<4}  ASR_def={mn(asr_df):.3f}±{sd_(asr_df):.3f}  "
              f"recall_def={mn(rec_df):.3f}±{sd_(rec_df):.3f}   (no-def ASR={mn(asr_no):.3f})")
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), cli.data_dir, cli.target,
                    cli.poison_rate, th, cli.seeds, round(mn(asr_no), 4),
                    round(mn(asr_df), 4), round(sd_(asr_df), 4),
                    round(mn(rec_df), 4), round(sd_(rec_df), 4), round(mn(filt), 1)])
        f.flush()
    f.close()
    print(f"\nAppended -> {cli.results_csv}")


if __name__ == "__main__":
    main()
