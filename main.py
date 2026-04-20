#!/usr/bin/env python3
# =============================================================================
# main.py — Single-Head EDL Experiment
# -----------------------------------------------------------------------------
# Ablation study: train one backbone per λ (no multi-head, no CBF fusion).
#
# Default λ schedule (10 values, log-uniform):
#   [0.01, 0.019, 0.036, 0.067, 0.126, 0.238, 0.448, 0.845, 1.592, 3.0]
#
# Each λ is trained 3 times (configurable via --runs).
#   → Total: 10 × 3 = 30 independent training runs.
#
# Usage:
#   python main.py                     # full run (10 λ × 3 runs = 30)
#   python main.py --runs 1            # smoke test (10 × 1 = 10)
#   python main.py --exp cifar100      # CIFAR-100 as ID
#   python main.py --lam-idx 0 3       # only λ indices 0..3
# =============================================================================

import os, sys, pickle, argparse
import numpy as np
import pandas as pd
import torch

from config import (ID_DATASET, NUM_EPOCHS, OUTPUT_DIR, out,
                    NUM_HEADS, LAMBDA_MIN, LAMBDA_MAX)
from data   import get_dataloaders
from experiment.runner import run_single

# ── Default λ schedule ────────────────────────────────────────────────────────
# Generated dynamically using log-uniform spacing from config
DEFAULT_LAMBDAS = np.logspace(np.log10(LAMBDA_MIN), np.log10(LAMBDA_MAX), NUM_HEADS).tolist()


def parse_args():
    parser = argparse.ArgumentParser(
        description='Single-Head EDL Ablation Experiment')
    parser.add_argument('--runs', type=int, default=3,
                        help='Repetitions per λ (default: 3)')
    parser.add_argument('--epochs', type=int, default=None,
                        help=f'Override NUM_EPOCHS (default: {NUM_EPOCHS})')
    parser.add_argument('--exp',
                        choices=['classical', 'cifar100', 'lt_mild', 'lt_heavy', 'mnist', 'dmnist'],
                        default='classical')
    parser.add_argument('--lam-idx', nargs=2, type=int, default=None,
                        metavar=('START', 'END'),
                        help='Run only λ indices in [START, END) '
                             '(0-indexed, default: all)')
    parser.add_argument('--lambdas', nargs='+', type=float, default=None,
                        help='Custom λ values (overrides default schedule)')
    return parser.parse_args()


args = parse_args()

# Override epochs if specified
if args.epochs is not None:
    import config
    config.NUM_EPOCHS = args.epochs
    from config import NUM_EPOCHS  # noqa: reimport after override

LAMBDAS = args.lambdas if args.lambdas else DEFAULT_LAMBDAS
N_RUNS  = args.runs

# Slice λ range if specified
if args.lam_idx is not None:
    start, end = args.lam_idx
    lam_indices = list(range(start, min(end, len(LAMBDAS))))
else:
    lam_indices = list(range(len(LAMBDAS)))

EXP_DATASET = {
    'classical': 'cifar10',
    'cifar100':  'cifar100',
    'lt_mild':   'cifar10_lt',
    'lt_heavy':  'cifar10_lt',
    'mnist':     'mnist',
    'dmnist':    'dmnist',
}[args.exp]

EXP_IMBALANCE = {'lt_mild': 0.1, 'lt_heavy': 0.01}.get(args.exp, None)

# ── Banner ────────────────────────────────────────────────────────────────────
total_runs = len(lam_indices) * N_RUNS
print(f"\n{'='*65}")
print(f"  Single-Head EDL Ablation  |  {EXP_DATASET}  |  {args.exp}")
print(f"  λ schedule : {[LAMBDAS[i] for i in lam_indices]}")
print(f"  Runs/λ     : {N_RUNS}")
print(f"  Total runs : {total_runs}")
print(f"  Epochs     : {NUM_EPOCHS}")
print(f"{'='*65}")

# ── Data ──────────────────────────────────────────────────────────────────────
dataloaders, num_classes, _ = get_dataloaders(EXP_DATASET, EXP_IMBALANCE)
ood_names = list(dataloaders['ood'].keys())
print(f"  OOD sets: {ood_names}\n")

# ── Run ───────────────────────────────────────────────────────────────────────
all_results = {}   # {lam_idx: [result_run0, result_run1, ...]}

completed = 0
for li in lam_indices:
    lam = LAMBDAS[li]
    all_results[li] = []

    for run_id in range(N_RUNS):
        completed += 1
        print(f"\n  ▸ Progress: {completed}/{total_runs}  "
              f"(λ={lam:.4f}, run {run_id+1}/{N_RUNS})")

        # Check if already complete
        from experiment.runner import ckpt_dir_single
        _last = os.path.join(
            ckpt_dir_single(li, lam, run_id, args.exp), 'latest.pt')
        if os.path.exists(_last):
            try:
                _s = torch.load(_last, map_location='cpu', weights_only=False)
                if _s.get('epoch', -1) >= NUM_EPOCHS - 1:
                    print(f"  ✓ λ={lam:.4f} run {run_id+1} complete — eval only")
            except Exception:
                pass

        result = run_single(lam, li, dataloaders, num_classes, ood_names,
                            run_id, exp_tag=args.exp)
        all_results[li].append(result)

# ── Aggregate ─────────────────────────────────────────────────────────────────

def agg(results, key):
    vals = [r['metrics'][key] for r in results
            if not np.isnan(float(r['metrics'].get(key, float('nan'))))]
    return (np.mean(vals), np.std(vals)) if vals else (float('nan'), float('nan'))

def fmt(m, s): return f"{m:.2f}±{s:.2f}"

# ── Table: Per-λ results ─────────────────────────────────────────────────────
print(f"\n{'═'*80}")
print(f"RESULTS — {EXP_DATASET.upper()} ({args.exp}) — Single-Head Ablation")
print(f"{'═'*80}")

# Table A — Re-EDL format (per λ)
rows_A = []
for li in lam_indices:
    results = all_results[li]
    lam = LAMBDAS[li]
    row = {'λ': f"{lam:.4f}"}
    row['Cls Acc']    = fmt(*agg(results, 'cls_acc'))
    row['Mis Detect'] = fmt(*agg(results, 'mis_detect_aupr'))
    for n in ood_names:
        row[f'OOD AUPR ({n})'] = fmt(*agg(results, f'aupr_{n}'))
    rows_A.append(row)

df_A = pd.DataFrame(rows_A)
path_A = out(f'single_head_{EXP_DATASET}_{args.exp}_table_A.csv')
df_A.to_csv(path_A, index=False)
print(f"\nTable A (Re-EDL format — per λ):")
print(df_A.to_string(index=False))

# Table B — Deep Ensemble format (per λ)
rows_B = []
for li in lam_indices:
    results = all_results[li]
    lam = LAMBDAS[li]
    row = {'λ': f"{lam:.4f}"}
    for k, label in [('cls_acc', 'Cls Acc'), ('nll', 'NLL'), ('brier', 'Brier'),
                     ('ece', 'ECE'), ('aurc', 'AURC')]:
        row[label] = fmt(*agg(results, k))
    for n in ood_names:
        row[f'AUROC ({n})'] = fmt(*agg(results, f'auroc_{n}'))
        row[f'FPR95 ({n})'] = fmt(*agg(results, f'fpr95_{n}'))
    rows_B.append(row)

df_B = pd.DataFrame(rows_B)
path_B = out(f'single_head_{EXP_DATASET}_{args.exp}_table_B.csv')
df_B.to_csv(path_B, index=False)
print(f"\nTable B (Deep Ensemble format — per λ):")
print(df_B.to_string(index=False))

# Table C — Efficiency
rows_C = []
for li in lam_indices:
    results = all_results[li]
    lam = LAMBDAS[li]
    if not results:
        continue
    r0 = results[0]['metrics']
    row = {
        'λ':         f"{lam:.4f}",
        'Params(M)': f"{r0['param_count']/1e6:.2f}",
        'Train(s)':  fmt(*agg(results, 'train_time_s')),
        'Inf(ms)':   f"{r0['inference_ms']:.3f}",
    }
    rows_C.append(row)

df_C = pd.DataFrame(rows_C)
path_C = out(f'single_head_{EXP_DATASET}_{args.exp}_efficiency.csv')
df_C.to_csv(path_C, index=False)
print(f"\nTable C (Efficiency):")
print(df_C.to_string(index=False))

# ── Detailed per-run table ────────────────────────────────────────────────────
rows_detail = []
for li in lam_indices:
    lam = LAMBDAS[li]
    for r in all_results[li]:
        row = {
            'λ':      lam,
            'run':    r['run_id'],
            'cls_acc': r['metrics']['cls_acc'],
            'ece':    r['metrics']['ece'],
            'nll':    r['metrics']['nll'],
            'brier':  r['metrics']['brier'],
            'aurc':   r['metrics']['aurc'],
            'mis_detect_aupr': r['metrics']['mis_detect_aupr'],
        }
        for n in ood_names:
            row[f'aupr_{n}']  = r['metrics'][f'aupr_{n}']
            row[f'auroc_{n}'] = r['metrics'][f'auroc_{n}']
            row[f'fpr95_{n}'] = r['metrics'][f'fpr95_{n}']
        rows_detail.append(row)

df_detail = pd.DataFrame(rows_detail)
path_detail = out(f'single_head_{EXP_DATASET}_{args.exp}_all_runs.csv')
df_detail.to_csv(path_detail, index=False)
print(f"\nDetailed per-run table saved to {path_detail}")

# ── Save pickle ───────────────────────────────────────────────────────────────
pkl = out(f'single_head_{EXP_DATASET}_{args.exp}_results.pkl')
with open(pkl, 'wb') as f:
    pickle.dump({
        'lambdas':    LAMBDAS,
        'lam_indices': lam_indices,
        'n_runs':     N_RUNS,
        'results':    {li: [{'metrics': r['metrics'],
                             'lambda': r['lambda'],
                             'run_id': r['run_id']}
                            for r in all_results[li]]
                       for li in lam_indices},
    }, f)

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n{'═'*80}")
print(f"SINGLE-HEAD ABLATION — SUMMARY")
print(f"{'═'*80}")
print(f"\n  {'λ':<10} {'Cls Acc':>14} {'ECE':>14} {'NLL':>14} "
      f"{'Mean OOD AUPR':>16} {'Mean OOD AUROC':>16}")
print(f"  {'-'*80}")

for li in lam_indices:
    results = all_results[li]
    lam = LAMBDAS[li]
    acc_m, acc_s  = agg(results, 'cls_acc')
    ece_m, ece_s  = agg(results, 'ece')
    nll_m, nll_s  = agg(results, 'nll')
    aupr_m, aupr_s   = agg(results, 'mean_ood_aupr')
    auroc_m, auroc_s  = agg(results, 'mean_ood_auroc')
    print(f"  {lam:<10.4f} {fmt(acc_m, acc_s):>14} "
          f"{fmt(ece_m, ece_s):>14} {fmt(nll_m, nll_s):>14} "
          f"{fmt(aupr_m, aupr_s):>16} {fmt(auroc_m, auroc_s):>16}")

# Find best λ for each metric
best_acc_li = max(lam_indices, key=lambda i: agg(all_results[i], 'cls_acc')[0])
best_ood_li = max(lam_indices, key=lambda i: agg(all_results[i], 'mean_ood_aupr')[0])
best_ece_li = min(lam_indices, key=lambda i: agg(all_results[i], 'ece')[0])

print(f"\n  Best λ for accuracy  : {LAMBDAS[best_acc_li]:.4f} "
      f"({fmt(*agg(all_results[best_acc_li], 'cls_acc'))}%)")
print(f"  Best λ for OOD AUPR : {LAMBDAS[best_ood_li]:.4f} "
      f"({fmt(*agg(all_results[best_ood_li], 'mean_ood_aupr'))}%)")
print(f"  Best λ for ECE      : {LAMBDAS[best_ece_li]:.4f} "
      f"({fmt(*agg(all_results[best_ece_li], 'ece'))})")

print(f"\n✅  All outputs saved to {OUTPUT_DIR}")
print(f"    Tables : {out('')}")
print(f"    Pickle : {pkl}")
