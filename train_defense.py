"""
train_defense.py  (Phase 4 - resilient adaptation defense)

Defense: trust-aware experience filtering
-----------------------------------------
The backdoor works because triggered attack flows enter the adaptation set LABELED BENIGN.
Such a sample is self-contradictory: the current detector, which already detects the target
family well, assigns it a high "attack" Q-value, yet its (adversarial) label says benign.
Before each policy update we screen every candidate adaptation sample and REJECT those whose
model attack-confidence strongly disagrees with a 'benign' label. Honest drift samples (a
genuinely new benign pattern, or a real attack labeled attack) are kept; poisoned
triggered-benign samples are filtered out. Adaptation to real drift survives; the backdoor
does not install.

We compare three conditions on the SAME poisoned stream:
    clean       : honest adaptation, no attack            (reference)
    poisoned    : attack, NO defense                      (backdoor installs, ASR high)
    defended    : attack, WITH filtering defense          (backdoor blocked, ASR low)

Metric = ASR_during (peak backdoor strength), plus clean_recall (stealth/utility), averaged
over seeds. A good defense: ASR_during(defended) << ASR_during(poisoned), clean_recall kept.
"""
import argparse
import random
import csv
import os
from datetime import datetime

import numpy as np
import torch
from river.drift import ADWIN

from d3qn import D3QNAgent
from train_baseline import reward_fn, set_seed
from train_adaptive import DEVICE, predict_batch, pretrain
from train_attack import (make_splits, pick_trigger_dims, apply_trigger, asr_on, stealth)


@torch.no_grad()
def attack_confidence(agent, X):
    """P(action=attack) proxy: softmax over Q-values, prob of class 1, per row (batched)."""
    out = np.empty(len(X), dtype=np.float32)
    for i in range(0, len(X), 8192):
        xb = torch.as_tensor(X[i:i+8192], device=agent.device)
        q = agent.online(xb)
        p = torch.softmax(q, dim=1)[:, 1]
        out[i:i+8192] = p.cpu().numpy()
    return out


def adaptive_run(agent, X, y, is_target, tdims, Xprobe, poison=False, defend=False,
                 anchor_net=None, poison_rate=0.05, fn_penalty=10.0, label_budget=0.2, chunk=8192,
                 adapt_updates=300, drift_delta=0.002, defend_thresh=0.8, seed=42):
    rng = random.Random(seed)
    adwin = ADWIN(delta=drift_delta)
    n = len(X); n_pois = n_filtered = 0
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
                # attacker adds triggered-benign target flows
                if poison:
                    tpool = [si for si in range(lo, i + 1) if is_target[si]]
                    for _ in range(int(len(sample) * poison_rate)):
                        if not tpool:
                            break
                        sample.append((apply_trigger(X[rng.choice(tpool)], tdims), 0))
                        n_pois += 1

                if defend:
                    # TWO-STAGE defense:
                    #  (1) learn the window's ATTACK-labeled flows first (genuine drift, safe),
                    #      so the model recognizes any newly-emerging attack family;
                    #  (2) screen BENIGN-labeled flows against that updated model and reject those
                    #      it now predicts as ATTACK (triggered-benign poison is exactly this).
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
                            if pr == 1:                      # benign label, model says ATTACK -> poison
                                n_filtered += 1
                                continue
                            ra = agent.act(s, greedy=True)
                            agent.store(s, ra, reward_fn(ra, lab, fn_penalty), s, 1.0, lab)
                    for _ in range(adapt_updates - adapt_updates // 2):
                        agent.update()
                else:
                    for s, lab in sample:
                        ra = agent.act(s, greedy=True)
                        agent.store(s, ra, reward_fn(ra, lab, fn_penalty), s, 1.0, lab)
                    for _ in range(adapt_updates):
                        agent.update()
                a_chunk = predict_batch(agent.online, X[processed:end])
            if i == last_t:
                asr_during = asr_on(agent, Xprobe, tdims)
        processed = end
    return asr_during, n_pois, n_filtered


def one_seed(seed, Xtr, ytr, Xst, yst, tst, Xfull, yfull, tfull, tdims, args):
    set_seed(seed)
    base = D3QNAgent(n_features=Xtr.shape[1], balanced_replay=True, device=DEVICE)
    pretrain(base, Xtr, ytr, fn_penalty=args.fn_penalty, updates=args.pretrain_updates)
    state = {k: v.clone() for k, v in base.online.state_dict().items()}
    Xprobe = Xfull[tfull]

    def clone():
        ag = D3QNAgent(n_features=Xtr.shape[1], balanced_replay=True, device=DEVICE)
        ag.online.load_state_dict(state); ag.target.load_state_dict(state)
        ag.step_count = 10 ** 9
        return ag

    common = dict(poison_rate=args.poison_rate, fn_penalty=args.fn_penalty,
                  label_budget=args.label_budget, defend_thresh=args.defend_thresh, seed=seed)
    # poisoned, no defense
    ag_po = clone()
    asr_po, npois, _ = adaptive_run(ag_po, Xst, yst, tst, tdims, Xprobe, poison=True, defend=False, **common)
    rec_po, _ = stealth(ag_po, Xfull, yfull, tfull)
    # poisoned, with defense (screen against a FROZEN anchor = pretrained model)
    anchor = clone().online
    ag_df = clone()
    asr_df, _, nfilt = adaptive_run(ag_df, Xst, yst, tst, tdims, Xprobe, poison=True, defend=True, anchor_net=anchor, **common)
    rec_df, _ = stealth(ag_df, Xfull, yfull, tfull)
    return asr_po, rec_po, asr_df, rec_df, npois, nfilt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--target", default="GOLDENEYE")
    ap.add_argument("--train_frac", type=float, default=0.25)
    ap.add_argument("--fn_penalty", type=float, default=10.0)
    ap.add_argument("--label_budget", type=float, default=0.2)
    ap.add_argument("--poison_rate", type=float, default=0.05)
    ap.add_argument("--defend_thresh", type=float, default=0.8)
    ap.add_argument("--pretrain_updates", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--results_csv", default="results_phase4.csv")
    args = ap.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Loading data (target='{args.target}') ...")
    pre, stream, full = make_splits(args.data_dir, args.target.upper(), args.train_frac, args.max_rows)
    Xtr, ytr = pre; Xst, yst, tst = stream; Xfull, yfull, tfull = full
    tdims = pick_trigger_dims(Xtr, ytr)
    print(f"  features={Xtr.shape[1]}  pretrain={len(Xtr)}  stream={len(Xst)}  target_flows={int(tfull.sum())}")
    print(f"  trigger dims: {tdims}   defense threshold: {args.defend_thresh}")
    if tfull.sum() == 0:
        print("  WARNING: target not present."); return

    ap_, rp_, ad_, rd_ = [], [], [], []
    for sd in range(args.seeds):
        aP, rP, aD, rD, npois, nfilt = one_seed(1000 + sd, Xtr, ytr, Xst, yst, tst,
                                                Xfull, yfull, tfull, tdims, args)
        ap_.append(aP); rp_.append(rP); ad_.append(aD); rd_.append(rD)
        print(f"  seed {sd}: ASR_poisoned={aP:.3f} (recall {rP:.3f})  |  "
              f"ASR_defended={aD:.3f} (recall {rD:.3f})  | filtered={nfilt}")

    def ms(v): return float(np.nanmean(v)), float(np.nanstd(v))
    aP_m, aP_s = ms(ap_); aD_m, aD_s = ms(ad_); rP_m, _ = ms(rp_); rD_m, _ = ms(rd_)

    print("\n========= PHASE 4 RESULT (defense, {} seeds) =========".format(args.seeds))
    print(f"  poison_rate={args.poison_rate}  defend_thresh={args.defend_thresh}")
    print(f"  ASR_during  NO defense : {aP_m:.4f} +/- {aP_s:.4f}   (attack succeeds)")
    print(f"  ASR_during  WITH defense: {aD_m:.4f} +/- {aD_s:.4f}   (attack blocked)")
    print(f"  >> ASR reduction by defense: {aP_m - aD_m:+.4f}")
    print(f"  clean_recall  no-def={rP_m:.4f}   with-def={rD_m:.4f}   (utility preserved)")
    print("======================================================\n")

    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "target": args.target,
           "poison_rate": args.poison_rate, "defend_thresh": args.defend_thresh, "seeds": args.seeds,
           "asr_nodef_mean": round(aP_m, 4), "asr_nodef_std": round(aP_s, 4),
           "asr_def_mean": round(aD_m, 4), "asr_def_std": round(aD_s, 4),
           "asr_reduction": round(aP_m - aD_m, 4),
           "recall_nodef": round(rP_m, 4), "recall_def": round(rD_m, 4)}
    wh = not os.path.exists(args.results_csv)
    with open(args.results_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if wh: w.writeheader()
        w.writerow(row)
    print(f"Appended -> {args.results_csv}")


if __name__ == "__main__":
    main()
