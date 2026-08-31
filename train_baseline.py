"""
train_baseline.py
Phase 1: train the CLEAN D3QN baseline and evaluate it.

--split temporal   : first 60% by time -> train, rest -> eval (respects causality; drift shows up)
--split stratified : class-balanced random split (clean measure of the detector's raw skill)

Usage:
    python train_baseline.py --data_dir data --split stratified
    python train_baseline.py --data_dir data --split temporal
"""
import argparse
import csv
import os
import random
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import (precision_recall_fscore_support,
                             confusion_matrix, accuracy_score)

from data_pipeline import build_dataset
from d3qn import D3QNAgent


def reward_fn(action, label, fn_penalty=10.0):
    if action == label:
        return 1.0
    if label == 1 and action == 0:      # false negative (missed attack)
        return -fn_penalty
    return -1.0                          # false positive


def train(agent, X, y, epochs=1, updates_per_step=1, log_every=20_000, fn_penalty=10.0):
    n = len(X)
    for ep in range(epochs):
        for i in range(n):
            s = X[i]
            a = agent.act(s, greedy=False)
            r = reward_fn(a, int(y[i]), fn_penalty)
            s2 = X[i + 1] if i + 1 < n else s
            done = float(i + 1 >= n)
            agent.store(s, a, r, s2, done, int(y[i]))
            for _ in range(updates_per_step):
                agent.update()
            if (i + 1) % log_every == 0:
                print(f"  [epoch {ep + 1}] step {i + 1}/{n}  eps={agent.epsilon():.3f}")


@torch.no_grad()
def evaluate(agent, X, y):
    preds = np.empty(len(X), dtype=np.int64)
    for i in range(len(X)):
        preds[i] = agent.act(X[i], greedy=True)
    p, r, f1, _ = precision_recall_fscore_support(
        y, preds, average="binary", zero_division=0)
    return {"precision": p, "recall": r, "f1": f1,
            "accuracy": accuracy_score(y, preds),
            "confusion_matrix": confusion_matrix(y, preds)}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", choices=["temporal", "stratified"], default="temporal")
    ap.add_argument("--train_frac", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--fn_penalty", type=float, default=10.0)
    ap.add_argument("--balanced_replay", type=int, default=1, help="1=on, 0=off")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results_csv", default="results.csv", help="append run metrics here")
    args = ap.parse_args()

    set_seed(args.seed)

    print(f"Loading + preprocessing data (split={args.split}) ...")
    data = build_dataset(args.data_dir, train_frac=args.train_frac,
                         split=args.split, seed=args.seed)
    print(f"  features={data['n_features']}  train={len(data['X_train'])}  "
          f"stream={len(data['X_stream'])}  "
          f"attack%%_train={100 * data['y_train'].mean():.2f}  "
          f"attack%%_stream={100 * data['y_stream'].mean():.2f}")

    agent = D3QNAgent(n_features=data["n_features"], gamma=args.gamma,
                      balanced_replay=bool(args.balanced_replay))

    print("Training clean D3QN baseline ...")
    train(agent, data["X_train"], data["y_train"],
          epochs=args.epochs, fn_penalty=args.fn_penalty)

    print("Evaluating ...")
    m = evaluate(agent, data["X_stream"], data["y_stream"])
    print(f"  Precision={m['precision']:.4f}  Recall={m['recall']:.4f}  "
          f"F1={m['f1']:.4f}  Accuracy={m['accuracy']:.4f}")
    print("  Confusion matrix [[TN FP] [FN TP]]:")
    print(m["confusion_matrix"])

    # --- append this run's metrics to a growing CSV log ---
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_dir": args.data_dir, "split": args.split,
        "balanced_replay": args.balanced_replay, "fn_penalty": args.fn_penalty,
        "gamma": args.gamma, "epochs": args.epochs, "seed": args.seed,
        "n_features": data["n_features"],
        "train_n": len(data["X_train"]), "stream_n": len(data["X_stream"]),
        "attack_pct_train": round(100 * float(data["y_train"].mean()), 2),
        "attack_pct_stream": round(100 * float(data["y_stream"].mean()), 2),
        "precision": round(m["precision"], 4), "recall": round(m["recall"], 4),
        "f1": round(m["f1"], 4), "accuracy": round(m["accuracy"], 4),
        "TN": int(m["confusion_matrix"][0, 0]), "FP": int(m["confusion_matrix"][0, 1]),
        "FN": int(m["confusion_matrix"][1, 0]), "TP": int(m["confusion_matrix"][1, 1]),
    }
    write_header = not os.path.exists(args.results_csv)
    with open(args.results_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)
    print(f"Appended metrics -> {args.results_csv}")

    torch.save(agent.online.state_dict(), "d3qn_baseline.pt")
    print("Saved model -> d3qn_baseline.pt")


if __name__ == "__main__":
    main()
