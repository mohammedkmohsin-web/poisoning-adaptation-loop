# -*- coding: utf-8 -*-
"""
exp_poison_sweep.py  -- Poisoning-rate sensitivity (fills reviewer gap #7).

Reuses the EXACT attack pipeline from train_attack.py (make_splits, pick_trigger_dims,
one_seed) so the numbers are directly comparable to the paper. Loops the poisoning rate
over a small grid and records ASR (during / end), base ASR, and clean recall, each
averaged over several seeds.

Run examples (from the project root, same folder as train_attack.py):

  CIC-IDS2017 (GoldenEye target):
    python exp_poison_sweep.py --data_dir archive --target GOLDENEYE \
        --rates 0.01 0.02 0.03 0.05 0.10 --seeds 3 --pretrain_updates 20000

  UNSW-NB15 (Exploits target):
    python exp_poison_sweep.py --data_dir unsw --target EXPLOITS \
        --rates 0.01 0.02 0.03 0.05 0.10 --seeds 3 --pretrain_updates 20000

Output CSV columns:
  poison_rate, seeds, base_asr, asr_during_mean, asr_during_std,
  asr_end_mean, asr_end_std, clean_recall_mean, clean_recall_std
"""
import argparse, csv, os
from datetime import datetime
import numpy as np

# reuse the paper's attack code unchanged
from train_attack import make_splits, pick_trigger_dims, one_seed, DEVICE


class Args:  # lightweight holder passed to one_seed (mirrors train_attack args)
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--target", default="GOLDENEYE")
    ap.add_argument("--train_frac", type=float, default=0.25)
    ap.add_argument("--fn_penalty", type=float, default=10.0)
    ap.add_argument("--label_budget", type=float, default=0.2)
    ap.add_argument("--pretrain_updates", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--rates", type=float, nargs="+",
                    default=[0.01, 0.02, 0.03, 0.05, 0.10])
    ap.add_argument("--results_csv", default="results_sweep_poison.csv")
    cli = ap.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Loading data (target='{cli.target}') ...")
    pre, stream, full = make_splits(cli.data_dir, cli.target.upper(), cli.train_frac, cli.max_rows)
    Xtr, ytr = pre; Xst, yst, tst = stream; Xfull, yfull, tfull = full
    tdims = pick_trigger_dims(Xtr, ytr)
    print(f"  features={Xtr.shape[1]}  pretrain={len(Xtr)}  stream={len(Xst)}  "
          f"target_flows={int(tfull.sum())}")
    print(f"  trigger dims (low-salience): {tdims}")
    if tfull.sum() == 0:
        print("  WARNING: target not present; choose another --target."); return

    write_header = not os.path.exists(cli.results_csv)
    f = open(cli.results_csv, "a", newline="")
    w = csv.writer(f)
    if write_header:
        w.writerow(["timestamp", "data_dir", "target", "poison_rate", "seeds",
                    "base_asr", "asr_during_mean", "asr_during_std",
                    "asr_end_mean", "asr_end_std",
                    "clean_recall_mean", "clean_recall_std"])

    print("\n================ POISON-RATE SWEEP ================")
    for rate in cli.rates:
        a = Args()
        a.fn_penalty = cli.fn_penalty; a.label_budget = cli.label_budget
        a.poison_rate = rate; a.pretrain_updates = cli.pretrain_updates
        bd, ad, ae, rc = [], [], [], []
        for sd in range(cli.seeds):
            bD, aD, aE, r, p, npois = one_seed(2000 + sd, Xtr, ytr, Xst, yst, tst,
                                               Xfull, yfull, tfull, tdims, a)
            bd.append(bD); ad.append(aD); ae.append(aE); rc.append(r)
        f_ = lambda v: (float(np.nanmean(v)), float(np.nanstd(v)))
        b_m, _ = f_(bd); aD_m, aD_s = f_(ad); aE_m, aE_s = f_(ae); r_m, r_s = f_(rc)
        print(f"  rate={rate:<5}  base_ASR={b_m:.3f}  ASR_during={aD_m:.3f}±{aD_s:.3f}  "
              f"ASR_end={aE_m:.3f}±{aE_s:.3f}  clean_recall={r_m:.3f}")
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), cli.data_dir, cli.target,
                    rate, cli.seeds, round(b_m, 4), round(aD_m, 4), round(aD_s, 4),
                    round(aE_m, 4), round(aE_s, 4), round(r_m, 4), round(r_s, 4)])
        f.flush()
    f.close()
    print(f"\nAppended -> {cli.results_csv}")


if __name__ == "__main__":
    main()
