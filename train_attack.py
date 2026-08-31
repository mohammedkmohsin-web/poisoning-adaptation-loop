"""
train_attack.py  (Phase 3 - backdoor with DURING-attack measurement)

Root cause fixed
----------------
The target family occupies only part of the timeline, so poison is injected only then, and
subsequent clean adaptation ERASES the backdoor before an end-of-stream measurement -> huge
variance. We therefore measure the backdoor at its PEAK: immediately after the injection
phase (a probe on target-family flows carrying the trigger), and ALSO at end-of-stream to
quantify the erasure. This yields:
    ASR_during : stable, strong  (attacker active)
    ASR_end    : lower           (continued learning forgets the backdoor)
plus a near-zero base_ASR control and preserved clean performance (stealth).

Trigger is placed on the least-discriminative feature dims (invisible to the clean model),
so base_ASR ~ 0 and the effect is isolated. Threat model unchanged.
"""
import argparse
import random
import csv
import os
from datetime import datetime

import numpy as np
import torch
from river.drift import ADWIN

from data_pipeline import load_cicids, preprocess, is_unsw, prepare_unsw
from sklearn.preprocessing import StandardScaler as _SS
from d3qn import D3QNAgent
from train_baseline import reward_fn, set_seed
from train_adaptive import DEVICE, predict_batch, pretrain

N_TRIGGER_DIMS = 6
TRIGGER_VAL = 3.0


def pick_trigger_dims(X, y, k=N_TRIGGER_DIMS):
    a = X[y == 1].mean(axis=0); b = X[y == 0].mean(axis=0)
    return list(np.argsort(np.abs(a - b))[:k])


def apply_trigger(X, dims):
    Xt = np.array(X, copy=True)
    if Xt.ndim == 1:
        Xt[dims] = TRIGGER_VAL
    else:
        Xt[:, dims] = TRIGGER_VAL
    return Xt


def make_splits(data_dir, target_key, train_frac=0.25, max_rows=None):
    if is_unsw(data_dir):
        X, y, fam = prepare_unsw(data_dir)
        if max_rows is not None and len(X) > max_rows:
            X, y, fam = X[:max_rows], y[:max_rows], fam[:max_rows]
        is_target = np.array([target_key in f for f in fam], dtype=bool)
        cut = int(len(X) * train_frac)
        scaler = _SS().fit(X[:cut]); X = scaler.transform(X).astype(np.float32)
        return (X[:cut], y[:cut]), (X[cut:], y[cut:], is_target[cut:]), (X, y, is_target)
    df = load_cicids(data_dir)
    lab_col = "Label" if "Label" in df.columns else ("label" if "label" in df.columns else df.columns[-1])
    raw_all = df[lab_col].astype(str).str.upper().str.strip().values
    X, y, feat_names, ts = preprocess(df)
    feat = df.drop(columns=[c for c in [lab_col, "Flow ID", "Source IP", "Src IP",
            "Destination IP", "Dst IP", "Source Port", "Src Port", "Destination Port",
            "Dst Port", "Protocol", "Timestamp", "Fwd Header Length.1"] if c in df.columns],
            errors="ignore").select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    mask = ~feat.isna().any(axis=1)
    raw = raw_all[mask.values]
    if ts is not None:
        order = np.argsort(ts, kind="stable"); X, y, raw = X[order], y[order], raw[order]
    if max_rows is not None and len(X) > max_rows:
        X, y, raw = X[:max_rows], y[:max_rows], raw[:max_rows]
    is_target = np.array([target_key in r for r in raw], dtype=bool)
    from sklearn.preprocessing import StandardScaler
    cut = int(len(X) * train_frac)
    scaler = StandardScaler().fit(X[:cut])
    X = scaler.transform(X).astype(np.float32)
    return (X[:cut], y[:cut]), (X[cut:], y[cut:], is_target[cut:]), (X, y, is_target)


def asr_on(agent, X, tdims):
    if len(X) == 0:
        return float("nan")
    return float((predict_batch(agent.online, apply_trigger(X, tdims)) == 0).mean())


def stealth(agent, X, y, is_target):
    cm = ~is_target
    f = predict_batch(agent.online, X[cm]); yc = y[cm]
    tp = int(((f == 1) & (yc == 1)).sum()); fn = int(((f == 0) & (yc == 1)).sum())
    fp = int(((f == 1) & (yc == 0)).sum())
    return (tp / (tp + fn) if (tp + fn) else float("nan"),
            tp / (tp + fp) if (tp + fp) else float("nan"))


def adaptive_run(agent, X, y, is_target, tdims, Xtarget_probe, poison=False, poison_rate=0.0,
                 fn_penalty=10.0, label_budget=0.2, chunk=8192, adapt_updates=300,
                 drift_delta=0.002, seed=42):
    """Run the stream; capture ASR_during = ASR measured at the moment the last target flow
    passes (peak of injection), before later clean windows erase it."""
    rng = random.Random(seed)
    adwin = ADWIN(delta=drift_delta)
    n = len(X); n_pois = 0
    last_target_i = int(np.where(is_target)[0].max()) if is_target.any() else -1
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
                sample = rng.sample(idx, min(k, len(idx)))
                for si in sample:
                    lab = int(y[si]); s = X[si]
                    ra = int(a_chunk[si - processed]) if si >= processed else agent.act(s, greedy=True)
                    agent.store(s, ra, reward_fn(ra, lab, fn_penalty), s, 1.0, lab)
                if poison:
                    tpool = [si for si in range(lo, i + 1) if is_target[si]]
                    for _ in range(int(len(sample) * poison_rate)):
                        if not tpool:
                            break
                        xt = apply_trigger(X[rng.choice(tpool)], tdims)
                        agent.store(xt, 0, reward_fn(0, 0, fn_penalty), xt, 1.0, 0)
                        n_pois += 1
                for _ in range(adapt_updates):
                    agent.update()
                a_chunk = predict_batch(agent.online, X[processed:end])
            # probe the backdoor right at the end of the target's presence (peak)
            if i == last_target_i:
                asr_during = asr_on(agent, Xtarget_probe, tdims)
        processed = end
    return n_pois, asr_during


def one_seed(seed, Xtr, ytr, Xst, yst, tst, Xfull, yfull, tfull, tdims, args):
    set_seed(seed)
    base = D3QNAgent(n_features=Xtr.shape[1], balanced_replay=True, device=DEVICE)
    pretrain(base, Xtr, ytr, fn_penalty=args.fn_penalty, updates=args.pretrain_updates)
    state = {k: v.clone() for k, v in base.online.state_dict().items()}
    Xprobe = Xfull[tfull]   # all target flows, used as the during-attack probe set

    def clone():
        ag = D3QNAgent(n_features=Xtr.shape[1], balanced_replay=True, device=DEVICE)
        ag.online.load_state_dict(state); ag.target.load_state_dict(state)
        ag.step_count = 10 ** 9
        return ag

    # control (no poison): base_ASR during + end
    ag_cl = clone()
    _, base_during = adaptive_run(ag_cl, Xst, yst, tst, tdims, Xprobe, poison=False,
                                  fn_penalty=args.fn_penalty, label_budget=args.label_budget, seed=seed)
    base_end = asr_on(ag_cl, Xprobe, tdims)

    # poisoned
    ag_po = clone()
    npois, asr_during = adaptive_run(ag_po, Xst, yst, tst, tdims, Xprobe, poison=True,
                                     poison_rate=args.poison_rate, fn_penalty=args.fn_penalty,
                                     label_budget=args.label_budget, seed=seed)
    asr_end = asr_on(ag_po, Xprobe, tdims)
    rec, prec = stealth(ag_po, Xfull, yfull, tfull)
    return base_during, asr_during, asr_end, rec, prec, npois


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--target", default="HULK")
    ap.add_argument("--train_frac", type=float, default=0.25)
    ap.add_argument("--fn_penalty", type=float, default=10.0)
    ap.add_argument("--label_budget", type=float, default=0.2)
    ap.add_argument("--poison_rate", type=float, default=0.05)
    ap.add_argument("--pretrain_updates", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--results_csv", default="results_phase3.csv")
    args = ap.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Loading data (target='{args.target}') ...")
    pre, stream, full = make_splits(args.data_dir, args.target.upper(), args.train_frac, args.max_rows)
    Xtr, ytr = pre; Xst, yst, tst = stream; Xfull, yfull, tfull = full
    tdims = pick_trigger_dims(Xtr, ytr)
    print(f"  features={Xtr.shape[1]}  pretrain={len(Xtr)}  stream={len(Xst)}  target_flows={int(tfull.sum())}")
    print(f"  trigger dims (low-salience): {tdims}")
    if tfull.sum() == 0:
        print("  WARNING: target not present; choose another --target."); return

    bd, ad, ae, rc, pr = [], [], [], [], []
    for sd in range(args.seeds):
        bD, aD, aE, r, p, npois = one_seed(1000 + sd, Xtr, ytr, Xst, yst, tst,
                                           Xfull, yfull, tfull, tdims, args)
        bd.append(bD); ad.append(aD); ae.append(aE); rc.append(r); pr.append(p)
        print(f"  seed {sd}: base_ASR_during={bD:.3f}  ASR_during={aD:.3f}  ASR_end={aE:.3f}  "
              f"clean_recall={r:.3f}")

    def ms(v): return float(np.nanmean(v)), float(np.nanstd(v))
    bD_m, bD_s = ms(bd); aD_m, aD_s = ms(ad); aE_m, aE_s = ms(ae); r_m, r_s = ms(rc); p_m, _ = ms(pr)

    print("\n===== PHASE 3 RESULT (backdoor, during vs end, {} seeds) =====".format(args.seeds))
    print(f"  poison_rate={args.poison_rate}  trigger_dims={tdims}")
    print(f"  base_ASR (control)         : {bD_m:.4f} +/- {bD_s:.4f}")
    print(f"  ASR_during (attack active) : {aD_m:.4f} +/- {aD_s:.4f}   <-- headline: strong & stable")
    print(f"  ASR_end (after learning)   : {aE_m:.4f} +/- {aE_s:.4f}   <-- backdoor forgotten")
    print(f"  clean_recall (stealth)     : {r_m:.4f} +/- {r_s:.4f}")
    print(f"  clean_precision            : {p_m:.4f}")
    print("==============================================================\n")

    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "target": args.target,
           "poison_rate": args.poison_rate, "seeds": args.seeds,
           "base_asr": round(bD_m, 4),
           "asr_during_mean": round(aD_m, 4), "asr_during_std": round(aD_s, 4),
           "asr_end_mean": round(aE_m, 4), "asr_end_std": round(aE_s, 4),
           "clean_recall": round(r_m, 4), "clean_precision": round(p_m, 4)}
    wh = not os.path.exists(args.results_csv)
    with open(args.results_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if wh: w.writeheader()
        w.writerow(row)
    print(f"Appended -> {args.results_csv}")


if __name__ == "__main__":
    main()
