#!/usr/bin/env python3
# =============================================================================
# main_reedl.py — Re-EDL Paper Validation Mimic
# -----------------------------------------------------------------------------
# Mimic the Re-EDL paper (Equation 12) strategy where the single best λ
# is selected by sweeping a linear range on the validation set.
#
# Linear schedule used: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
#
# Usage:
#   python main_reedl.py --exp cifar100       # Search for CIFAR-100's best λ
#   python main_reedl.py --runs 1             # smoke test
# =============================================================================

import os, sys, pickle, argparse
import numpy as np
import pandas as pd
import torch

from config import (ID_DATASET, NUM_EPOCHS, OUTPUT_DIR, out)
from data   import get_dataloaders
from experiment.runner import run_single

# ── Default λ schedule ────────────────────────────────────────────────────────
# Linear schedule used in the Re-EDL paper for validation search
DEFAULT_LAMBDAS = np.around(np.arange(0.1, 1.1, 0.1), decimals=1).tolist()


def parse_args():
    parser = argparse.ArgumentParser(
        description='Re-EDL Sweep Experiment (Linear λ [0.1, 1.0])')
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
print(f"  Re-EDL Sweep Experiment   |  {EXP_DATASET}  |  {args.exp}")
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
print(f"RESULTS — {EXP_DATASET.upper()} ({args.exp}) — Re-EDL Linear Sweep")
print(f"{'═'*80}")

# Table A — Re-EDL format (per λ)
rows_A = []
for li in lam_indices:
    results = all_results[li]
    lam = LAMBDAS[li]
    row = {'λ': f"{lam:.1f}"}
    row['Cls Acc']    = fmt(*agg(results, 'cls_acc'))
    row['Mis Detect'] = fmt(*agg(results, 'mis_detect_aupr'))
    for n in ood_names:
        row[f'OOD AUPR ({n})'] = fmt(*agg(results, f'aupr_{n}'))
    rows_A.append(row)

df_A = pd.DataFrame(rows_A)
path_A = out(f'reedl_sweep_{EXP_DATASET}_{args.exp}_table_A.csv')
df_A.to_csv(path_A, index=False)
print(f"\nTable A (Re-EDL format — per λ):")
print(df_A.to_string(index=False))

# Table B — Deep Ensemble format (per λ)
rows_B = []
for li in lam_indices:
    results = all_results[li]
    lam = LAMBDAS[li]
    row = {'λ': f"{lam:.1f}"}
    for k, label in [('cls_acc', 'Cls Acc'), ('nll', 'NLL'), ('brier', 'Brier'),
                     ('ece', 'ECE'), ('aurc', 'AURC')]:
        row[label] = fmt(*agg(results, k))
    for n in ood_names:
        row[f'AUROC ({n})'] = fmt(*agg(results, f'auroc_{n}'))
        row[f'FPR95 ({n})'] = fmt(*agg(results, f'fpr95_{n}'))
    rows_B.append(row)

df_B = pd.DataFrame(rows_B)
path_B = out(f'reedl_sweep_{EXP_DATASET}_{args.exp}_table_B.csv')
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
        'λ':         f"{lam:.1f}",
        'Params(M)': f"{r0['param_count']/1e6:.2f}",
        'Train(s)':  fmt(*agg(results, 'train_time_s')),
        'Inf(ms)':   f"{r0['inference_ms']:.3f}",
    }
    rows_C.append(row)

df_C = pd.DataFrame(rows_C)
path_C = out(f'reedl_sweep_{EXP_DATASET}_{args.exp}_efficiency.csv')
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
path_detail = out(f'reedl_sweep_{EXP_DATASET}_{args.exp}_all_runs.csv')
df_detail.to_csv(path_detail, index=False)
print(f"\nDetailed per-run table saved to {path_detail}")

# ── Save pickle ───────────────────────────────────────────────────────────────
pkl = out(f'reedl_sweep_{EXP_DATASET}_{args.exp}_results.pkl')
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
print(f"RE-EDL SWEEP — SUMMARY")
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
    print(f"  {lam:<10.1f} {fmt(acc_m, acc_s):>14} "
          f"{fmt(ece_m, ece_s):>14} {fmt(nll_m, nll_s):>14} "
          f"{fmt(aupr_m, aupr_s):>16} {fmt(auroc_m, auroc_s):>16}")

# Find best λ for each metric
best_acc_li = max(lam_indices, key=lambda i: agg(all_results[i], 'cls_acc')[0])
best_ood_li = max(lam_indices, key=lambda i: agg(all_results[i], 'mean_ood_aupr')[0])
best_ece_li = min(lam_indices, key=lambda i: agg(all_results[i], 'ece')[0])

print(f"\n  Best λ for accuracy  : {LAMBDAS[best_acc_li]:.1f} "
      f"({fmt(*agg(all_results[best_acc_li], 'cls_acc'))}%)")
print(f"  Best λ for OOD AUPR : {LAMBDAS[best_ood_li]:.1f} "
      f"({fmt(*agg(all_results[best_ood_li], 'mean_ood_aupr'))}%)")
print(f"  Best λ for ECE      : {LAMBDAS[best_ece_li]:.1f} "
      f"({fmt(*agg(all_results[best_ece_li], 'ece'))})")

print(f"\n✅  All outputs saved to {OUTPUT_DIR}")
print(f"    Tables : {out('')}")
print(f"    Pickle : {pkl}")
