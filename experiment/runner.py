# =============================================================================
# experiment/runner_single.py — Single-head training and evaluation
# =============================================================================
#
# Unlike the multi-head DempsterEDL runner, this trains a plain backbone
# with a SINGLE fixed λ (no CBF fusion, no multi-head architecture).
#
# Purpose: Ablation study — isolate the effect of each λ value independently.
#   - Each λ gets its own backbone trained from scratch
#   - Each λ is repeated N times (default 3) for statistical significance
#   - Results are aggregated per-λ to show how λ affects accuracy, OOD, etc.
# =============================================================================

import os, time, copy
import numpy as np
import torch
import torch.optim as optim

from config import (NUM_EPOCHS, BATCH_SIZE, SEED, ID_DATASET)
from models       import get_backbone
from edl_core     import one_hot, compute_opinion
from evaluation.metrics_exp2 import compute_all_metrics_exp2
from experiment.ckpt import save_checkpoint, load_checkpoint

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


# ── Checkpoint directory for single-head runs ─────────────────────────────────

def ckpt_dir_single(lam_idx: int, lam_val: float, run_id: int,
                    exp_tag: str = 'classical') -> str:
    """
    outputs/checkpoints/{exp_tag}/single_head/lam{idx}_{val}/run{run_id}/
    """
    from config import OUTPUT_DIR
    lam_str = f"lam{lam_idx}_{lam_val:.4f}"
    d = os.path.join(OUTPUT_DIR, 'checkpoints', exp_tag,
                     'single_head', lam_str, f"run{run_id}")
    os.makedirs(d, exist_ok=True)
    return d


def set_seed(seed):
    import random
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── Efficiency ────────────────────────────────────────────────────────────────

def count_params(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable}


@torch.no_grad()
def measure_inference_time(model, loader, lam, num_classes, n_batches=50):
    model.eval()
    for x, _ in loader:
        logits = model(x.to(device))
        compute_opinion(logits, lam, num_classes)
        break  # warmup
    times = []
    for i, (x, _) in enumerate(loader):
        if i >= n_batches: break
        x = x.to(device)
        if device.type == 'cuda': torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(x)
        compute_opinion(logits, lam, num_classes)
        if device.type == 'cuda': torch.cuda.synchronize()
        times.append((time.perf_counter()-t0) / x.size(0) * 1000)
    return float(np.mean(times))


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_single(model, lam, num_classes, dataloaders, ood_names):
    """Evaluate a single-head (plain backbone + one λ)."""
    model.eval()
    all_P, all_u, all_labels = [], [], []

    # Use 'test' loader for final metrics, fallback to 'val' if not present
    loader_id = dataloaders.get('test', dataloaders['val'])
    
    for x, y in loader_id:
        x = x.to(device)
        logits = model(x)
        _, S, P, b, u = compute_opinion(logits, lam, num_classes)
        all_P.append(P.cpu().numpy())
        all_u.append(u.cpu().numpy())
        all_labels.append(y.numpy())

    P_np  = np.concatenate(all_P)
    u_np  = np.concatenate(all_u)
    labs  = np.concatenate(all_labels)

    # Uncertainty scores for OOD
    from scipy.special import digamma, gammaln

    def _scores(loader):
        MP, UM, DE, MI = [], [], [], []
        for x, _ in loader:
            x = x.to(device)
            logits = model(x)
            alpha, S, P, b, u = compute_opinion(logits, lam, num_classes)
            P_np_  = P.cpu().numpy()
            u_np_  = u.cpu().numpy()
            K      = P_np_.shape[1]

            MP.append(P_np_.max(axis=1))    # high = confident
            UM.append(u_np_)                # high = uncertain

            # DE and MI from alpha
            a_np_  = alpha.cpu().numpy()
            a0     = a_np_.sum(axis=1)
            log_B  = gammaln(a_np_).sum(axis=1) - gammaln(a0)
            de     = (log_B + (a0 - K) * digamma(a0)
                      - ((a_np_ - 1) * digamma(a_np_)).sum(axis=1))
            p_bar  = a_np_ / a0[:, None]
            H_mean = -(p_bar * np.log(p_bar + 1e-10)).sum(axis=1)
            E_Hp   = (p_bar * (digamma(a_np_ + 1)
                              - digamma(a0 + 1)[:, None])).sum(axis=1)
            mi     = H_mean - E_Hp
            DE.append(de)
            MI.append(mi)
        return {k: np.concatenate(v) for k, v in
                zip(['MP', 'UM', 'DE', 'MI'], [MP, UM, DE, MI])}

    id_scores  = _scores(loader_id)
    ood_scores = {n: _scores(dataloaders['ood'][n]) for n in ood_names}

    metrics = compute_all_metrics_exp2(P_np, u_np, labs,
                                       id_scores, ood_scores, ood_names)
    return metrics


# ── Main training function ────────────────────────────────────────────────────

def run_single(lam: float, lam_idx: int, dataloaders: dict,
               num_classes: int, ood_names: list,
               run_id: int = 0, exp_tag: str = 'classical') -> dict:
    """
    Train and evaluate a SINGLE-HEAD EDL model (plain backbone + one λ).

    Parameters
    ----------
    lam         : the fixed λ prior weight for this run
    lam_idx     : index of this λ in the lambda schedule (for naming)
    dataloaders : {'train', 'val', 'ood': {name: loader}}
    num_classes : K
    ood_names   : list of OOD dataset names
    run_id      : repetition index (0, 1, 2)
    exp_tag     : experiment tag for checkpoint directory
    """
    print(f"\n{'='*65}")
    print(f"  Single-Head EDL — λ={lam:.4f} (idx {lam_idx})  run {run_id+1}")
    print(f"{'='*65}")

    set_seed(SEED + lam_idx * 1000 + run_id * 100)
    ckpt_d = ckpt_dir_single(lam_idx, lam, run_id, exp_tag)

    # Build plain backbone (no DempsterEDL wrapper)
    model = get_backbone(num_classes=num_classes).to(device)
    params = count_params(model)
    print(f"  Params : {params['total']:,}  |  λ = {lam:.4f}")

    # Optimizer — same schedule as multi-head
    lr        = 1e-3 if ID_DATASET == 'mnist' else 1e-4
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = (optim.lr_scheduler.StepLR(optimizer, 15, 0.1)
                 if ID_DATASET == 'mnist' else
                 optim.lr_scheduler.MultiStepLR(optimizer, [100, 150], 0.1))

    # Resume
    _m, _o, metrics_log = load_checkpoint(model, optimizer, ckpt_d, 'latest')
    start_epoch = 0
    if metrics_log is not None:
        model, optimizer = _m, _o
        start_epoch = metrics_log.get('last_epoch', 0) + 1
        print(f"  Resumed from epoch {start_epoch}")
    else:
        metrics_log = {'train_loss': [], 'val_loss': [], 'val_acc': [],
                       'last_epoch': -1}

    best_val_acc = 0.0
    best_wts     = copy.deepcopy(model.state_dict())
    t0           = time.time()

    for epoch in range(start_epoch, NUM_EPOCHS):

        # Train
        model.train()
        run_loss = 0.0
        for x, y in dataloaders['train']:
            x, y = x.to(device), y.to(device)
            y_oh = one_hot(y, num_classes)
            optimizer.zero_grad()
            logits = model(x)
            _, _, P, _, _ = compute_opinion(logits, lam, num_classes)
            loss = ((y_oh - P) ** 2).sum(dim=1).mean()
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * x.size(0)
        metrics_log['train_loss'].append(
            run_loss / len(dataloaders['train'].dataset))

        # Validate
        model.eval()
        run_loss = run_corr = 0
        with torch.no_grad():
            for x, y in dataloaders['val']:
                x, y = x.to(device), y.to(device)
                y_oh = one_hot(y, num_classes)
                logits = model(x)
                _, _, P, _, _ = compute_opinion(logits, lam, num_classes)
                run_loss += ((y_oh - P) ** 2).sum(dim=1).mean().item() * x.size(0)
                run_corr += (P.argmax(1) == y).sum().item()

        val_acc  = run_corr / len(dataloaders['val'].dataset)
        val_loss = run_loss / len(dataloaders['val'].dataset)
        metrics_log['val_loss'].append(val_loss)
        metrics_log['val_acc'].append(val_acc)
        metrics_log['last_epoch'] = epoch

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_wts     = copy.deepcopy(model.state_dict())
            save_checkpoint(model, optimizer, epoch, metrics_log, ckpt_d, 'best')

        scheduler.step()
        if (epoch + 1) % max(1, NUM_EPOCHS // 5) == 0 or epoch == NUM_EPOCHS - 1:
            print(f"  ep {epoch+1:3d}/{NUM_EPOCHS}  "
                  f"val_acc={val_acc:.4f}  val_loss={val_loss:.5f}")
        save_checkpoint(model, optimizer, epoch, metrics_log, ckpt_d, 'latest')

    train_time = time.time() - t0
    print(f"\n  Training done in {train_time:.0f}s")

    # Final evaluation on best checkpoint
    model.load_state_dict(best_wts)
    model.eval()
    metrics = evaluate_single(model, lam, num_classes, dataloaders, ood_names)
    metrics['param_count']  = params['total']
    metrics['train_time_s'] = train_time
    metrics['inference_ms'] = measure_inference_time(
        model, dataloaders.get('test', dataloaders['val']), lam, num_classes)
    metrics['best_val_acc'] = best_val_acc * 100

    print(f"\n  ── λ={lam:.4f} run {run_id+1} ──")
    print(f"  cls_acc={metrics['cls_acc']:.2f}%  ECE={metrics['ece']:.4f}  "
          f"NLL={metrics['nll']:.4f}")
    print(f"  Mis Detect={metrics['mis_detect_aupr']:.2f}%")
    for n in ood_names:
        print(f"  OOD ({n}): AUPR={metrics[f'aupr_{n}']:.2f}%  "
              f"AUROC={metrics[f'auroc_{n}']:.2f}%  "
              f"FPR95={metrics[f'fpr95_{n}']:.4f}")

    return {
        'metrics':   metrics,
        'train_log': metrics_log,
        'lambda':    lam,
        'lam_idx':   lam_idx,
        'run_id':    run_id,
    }
