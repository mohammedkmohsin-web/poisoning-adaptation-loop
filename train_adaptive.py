"""
train_adaptive.py  (GPU / batched, fast)
Phase 2: online drift adaptation for the D3QN NIDS.

Speed design
------------
- Pretraining runs in MINIBATCHES on the GPU (vectorized), not one-flow-at-a-time.
- During streaming, predictions are computed in large batches on the GPU; the ADWIN
  drift detector and windowed-recall bookkeeping are done on the resulting numpy arrays.
- --max_rows caps the total rows for a quick smoke test on real data.

Conditions compared on the SAME stream:
    no-adapt : agent frozen after pretraining  -> recall collapses under drift
    adapt    : agent adapts on detected drift  -> recall recovers
"""
import argparse
import random
import csv
import os
from datetime import datetime

import numpy as np
import torch
from river.drift import ADWIN

from data_pipeline import load_cicids, preprocess, temporal_order
from d3qn import D3QNAgent, DuelingQNet
from train_baseline import reward_fn, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- data
def make_streams(data_dir, train_frac=0.4, simulate_drift=False, max_rows=None):
    df = load_cicids(data_dir)
    X, y, feat_names, ts = preprocess(df)
    X, y = temporal_order(X, y, ts)
    if max_rows is not None and len(X) > max_rows:
        X, y = X[:max_rows], y[:max_rows]

    from sklearn.preprocessing import StandardScaler
    cut = int(len(X) * train_frac)
    scaler = StandardScaler().fit(X[:cut])
    X = scaler.transform(X).astype(np.float32)

    X_tr, y_tr = X[:cut], y[:cut]
    X_st, y_st = X[cut:], y[cut:]
    if simulate_drift:
        order = np.argsort(y_st, kind="stable")     # benign first, attacks later
        X_st, y_st = X_st[order], y_st[order]
    return X_tr, y_tr, X_st, y_st, feat_names


# --------------------------------------------------------------- batched Q-prediction
@torch.no_grad()
def predict_batch(net, X, batch=8192):
    net.eval()
    out = np.empty(len(X), dtype=np.int64)
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i+batch], device=DEVICE)
        out[i:i+batch] = net(xb).argmax(1).cpu().numpy()
    return out


# ------------------------------------------------------------------- pretrain (batched)
def pretrain(agent, X, y, fn_penalty=10.0, passes=1, updates=4000, log_every=1000):
    """
    Fill the replay buffer once (vectorized rewards), then run 'updates' minibatch
    gradient steps on the GPU. Much faster than per-flow updates and enough to fit
    this near-contextual-bandit task.
    """
    # initial greedy-ish predictions to compute rewards for the buffer
    preds = predict_batch(agent.online, X)
    for i in range(len(X)):
        a = int(preds[i]); lab = int(y[i])
        r = reward_fn(a, lab, fn_penalty)
        s2 = X[i + 1] if i + 1 < len(X) else X[i]
        agent.store(X[i], a, r, s2, float(i + 1 >= len(X)), lab)
    for u in range(updates):
        agent.update()
        if (u + 1) % log_every == 0:
            print(f"  [pretrain] update {u+1}/{updates}")


# --------------------------------------------------------------- streaming evaluation
def run_stream(agent, X, y, adapt, fn_penalty=10.0, label_budget=0.2,
               chunk=8192, adapt_updates=300, drift_delta=0.002,
               window_metrics=20_000, seed=42):
    rng = random.Random(seed)
    adwin = ADWIN(delta=drift_delta)
    n = len(X)
    wm = min(window_metrics, max(1, n // 6))
    preds = np.empty(n, dtype=np.int64)
    recalls, n_drifts = [], 0
    win_tp = win_fn = 0
    processed = 0

    while processed < n:
        end = min(processed + chunk, n)
        # batch-predict this chunk on GPU
        a_chunk = predict_batch(agent.online, X[processed:end])
        for j in range(end - processed):
            i = processed + j
            a = int(a_chunk[j]); label = int(y[i]); preds[i] = a
            if label == 1:
                win_tp += (a == 1); win_fn += (a == 0)
            if (i + 1) % wm == 0:
                recalls.append(win_tp / (win_tp + win_fn) if (win_tp + win_fn) else float("nan"))
                win_tp = win_fn = 0
            adwin.update(0 if a == label else 1)
            if adapt and adwin.drift_detected:
                n_drifts += 1
                lo = max(0, i - chunk)                       # recent window for adaptation
                idx = list(range(lo, i + 1))
                k = max(1, int(len(idx) * label_budget))
                for si in rng.sample(idx, min(k, len(idx))):
                    ra = int(a_chunk[si - processed]) if si >= processed else agent.act(X[si], greedy=True)
                    agent.store(X[si], ra, reward_fn(ra, int(y[si]), fn_penalty), X[si], 1.0, int(y[si]))
                for _ in range(adapt_updates):
                    agent.update()
                a_chunk = predict_batch(agent.online, X[processed:end])  # refresh after adapting
        processed = end

    final = predict_batch(agent.online, X)
    tp = int(((final == 1) & (y == 1)).sum()); fn = int(((final == 0) & (y == 1)).sum())
    fp = int(((final == 1) & (y == 0)).sum()); tn = int(((final == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    m = {"precision": prec, "recall": rec, "f1": f1,
         "accuracy": (tp + tn) / n, "cm": (tn, fp, fn, tp)}
    return recalls, m, n_drifts


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--train_frac", type=float, default=0.4)
    ap.add_argument("--simulate_drift", action="store_true")
    ap.add_argument("--fn_penalty", type=float, default=10.0)
    ap.add_argument("--label_budget", type=float, default=0.2)
    ap.add_argument("--pretrain_updates", type=int, default=4000)
    ap.add_argument("--max_rows", type=int, default=None, help="cap rows for a quick test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results_csv", default="results_phase2.csv")
    args = ap.parse_args()

    set_seed(args.seed)
    print(f"Device: {DEVICE}")
    print(f"Loading data (simulate_drift={args.simulate_drift}, max_rows={args.max_rows}) ...")
    X_tr, y_tr, X_st, y_st, feats = make_streams(
        args.data_dir, args.train_frac, args.simulate_drift, args.max_rows)
    nf = X_tr.shape[1]
    print(f"  features={nf}  pretrain={len(X_tr)}  stream={len(X_st)}  "
          f"attack%%_pretrain={100*y_tr.mean():.2f}  attack%%_stream={100*y_st.mean():.2f}")

    print("Pretraining clean D3QN (batched on GPU) ...")
    base = D3QNAgent(n_features=nf, balanced_replay=True, device=DEVICE)
    pretrain(base, X_tr, y_tr, fn_penalty=args.fn_penalty, updates=args.pretrain_updates)
    state = {k: v.clone() for k, v in base.online.state_dict().items()}

    def clone():
        ag = D3QNAgent(n_features=nf, balanced_replay=True, device=DEVICE)
        ag.online.load_state_dict(state); ag.target.load_state_dict(state)
        ag.step_count = 10 ** 9
        return ag

    print("Streaming WITHOUT adaptation ...")
    rec_no, m_no, _ = run_stream(clone(), X_st, y_st, adapt=False,
                                 fn_penalty=args.fn_penalty, seed=args.seed)
    print("Streaming WITH adaptation ...")
    rec_ad, m_ad, ndr = run_stream(clone(), X_st, y_st, adapt=True,
                                   fn_penalty=args.fn_penalty,
                                   label_budget=args.label_budget, seed=args.seed)

    print("\n================ PHASE 2 RESULT ================")
    print(f"  drifts detected: {ndr}")
    print(f"  NO-ADAPT (frozen): Recall={m_no['recall']:.4f}  F1={m_no['f1']:.4f}  Prec={m_no['precision']:.4f}")
    print(f"  ADAPT   (online) : Recall={m_ad['recall']:.4f}  F1={m_ad['f1']:.4f}  Prec={m_ad['precision']:.4f}")
    print(f"  recall recovery: {m_ad['recall'] - m_no['recall']:+.4f}")
    print("  windowed recall (no-adapt):", [round(r, 3) for r in rec_no])
    print("  windowed recall (adapt)   :", [round(r, 3) for r in rec_ad])
    print("===============================================\n")

    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "data_dir": args.data_dir, "simulate_drift": args.simulate_drift,
           "max_rows": args.max_rows, "drifts": ndr, "label_budget": args.label_budget,
           "recall_noadapt": round(m_no["recall"], 4), "f1_noadapt": round(m_no["f1"], 4),
           "recall_adapt": round(m_ad["recall"], 4), "f1_adapt": round(m_ad["f1"], 4),
           "recall_recovery": round(m_ad["recall"] - m_no["recall"], 4)}
    wh = not os.path.exists(args.results_csv)
    with open(args.results_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if wh: w.writeheader()
        w.writerow(row)
    print(f"Appended -> {args.results_csv}")


if __name__ == "__main__":
    main()
