import os
import re
import argparse

import numpy as np
import pandas as pd
import torch


def calculateAdv(dataset: torch.Tensor) -> float:
    positive_label = dataset[dataset[:, -1] == 1][:, -2]
    negative_label = dataset[dataset[:, -1] == 0][:, -2]
    prob_TP = (positive_label == 1).float().mean().item()
    prob_FP = (negative_label == 1).float().mean().item()
    return (prob_TP - prob_FP)

import numpy as _np


def membership_metrics(y_true, score, fpr_points=(0.001, 0.01, 0.1)):
    """
    y_true : 1D array-like of {0,1} membership labels
    score  : 1D array-like, higher = more member-like
    returns: dict with 'auc', 'tpr@<fpr>' for each requested fpr, and 'n'
    """
    import sklearn.metrics as _m
    y = _np.asarray(y_true).astype(int)
    s = _np.asarray(score, dtype=float)
    out = {'n': int(len(y))}
    # need both classes present for a defined ROC
    if len(_np.unique(y)) < 2 or not _np.isfinite(s).all():
        out['auc'] = float('nan')
        for f in fpr_points:
            out[f'tpr@{f:g}'] = float('nan')
        return out
    out['auc'] = float(_m.roc_auc_score(y, s))
    fpr, tpr, _ = _m.roc_curve(y, s)
    for f in fpr_points:
        # largest TPR achievable without exceeding the target FPR
        ok = fpr <= f
        out[f'tpr@{f:g}'] = float(tpr[ok].max()) if ok.any() else 0.0
    return out


def _advantages(pred_dir):
    """
    All (filename, advantage) pairs in a predictions directory.

    The advantage is recomputed from the saved tensor (source of truth),
    not parsed from the filename.
    """
    out = []
    if not os.path.isdir(pred_dir):
        return out
    for f in sorted(os.listdir(pred_dir)):
        if not f.endswith('.pt'):
            continue
        obj = torch.load(os.path.join(pred_dir, f))
        if isinstance(obj, dict) and 'metrics' in obj:
            out.append((f, obj['metrics']))
    return out


def _leakage(metrics_dict):
    auc = metrics_dict.get('auc', float('nan'))
    return abs(auc - 0.5) if np.isfinite(auc) else np.nan


def _tpr_keys(metrics_dict):
    return [k for k in metrics_dict if k.startswith('tpr@')]


def collect(attack_root, labels, train_seeds, verbose=True, select='auc'):
    if select not in ('auc', 'per-metric'):
        raise ValueError(f"select must be 'auc' or 'per-metric', got {select!r}")

    def best_of(pred_dir):
        """-> (metrics dict for the row, n_configs) or None."""
        ms = _advantages(pred_dir)
        if not ms:
            return None
        best = max(ms, key=lambda km: (_leakage(km[1])
                                       if np.isfinite(_leakage(km[1])) else -1))[1]
        if select == 'auc':
            return dict(best), len(ms)
        row = {'auc': best.get('auc', np.nan)}
        keys = set()
        for _, m in ms:
            keys.update(_tpr_keys(m))
        for k in sorted(keys):
            vals = [m[k] for _, m in ms if np.isfinite(m.get(k, np.nan))]
            row[k] = max(vals) if vals else np.nan
        return row, len(ms)

    all_labels = list(labels)
    if 'baseline' not in all_labels and os.path.isdir(
            os.path.join(attack_root, 'baseline')):
        all_labels = ['baseline'] + all_labels

    rows = []
    for label in all_labels:
        for s in train_seeds:
            b = best_of(os.path.join(attack_root, label, f's{s}', 'predictions'))
            if not b:
                if verbose:
                    print(f'[eval] skipping {label} s{s}: no predictions')
                continue
            m, n = b
            row = {'label': label, 'train_seed': s, 'n_attacks': n,
                   'best_auc': m.get('auc', np.nan)}
            for k in _tpr_keys(m):
                row[k] = m.get(k, np.nan)
            rows.append(row)
            if verbose:
                tpr_str = ' '.join(f'{k}={m[k]:.3f}' for k in _tpr_keys(m))
                print(f'[eval] {label} s{s} [{select}]: best AUC '
                      f'{m.get("auc", float("nan")):.4f} '
                      f'{tpr_str} over {n} attacks')
    return pd.DataFrame(rows)


def add_privacy_gain(df, baseline_label='baseline', pairing='seed',
                     verbose=True):
    if pairing not in ('seed', 'positional'):
        raise ValueError(f"pairing must be 'seed' or 'positional', got {pairing!r}")
    if not len(df):
        return df
    metric_cols = ['best_auc'] + [c for c in df.columns if c.startswith('tpr@')]
    base = df[df['label'] == baseline_label].sort_values('train_seed')
    if not len(base) and verbose:
        print(f'[eval] WARNING: no "{baseline_label}" rows; privacy gains will be NaN')

    if pairing == 'seed' or not len(base):
        base_ix = base.set_index('train_seed')
        for c in metric_cols:
            ref = df['train_seed'].map(base_ix[c]) if len(base) else np.nan
            df[f'gain_{c}'] = ref - df[c]
        if verbose and len(base):
            missing = sorted(set(df['train_seed']) - set(base_ix.index))
            if missing:
                print(f'[eval] WARNING: no baseline for train seed(s) {missing}; '
                      'their gains are NaN (consider pairing="positional")')
        return df

    base_vals = {c: base[c].to_list() for c in metric_cols}
    n_base = len(base)
    for c in metric_cols:
        df[f'gain_{c}'] = np.nan
    warned = False
    for label, g in df.groupby('label'):
        order = g.sort_values('train_seed').index
        for rank, ix in enumerate(order):
            if rank >= n_base:
                warned = True
                continue
            for c in metric_cols:
                df.loc[ix, f'gain_{c}'] = base_vals[c][rank] - df.loc[ix, c]
    if verbose:
        bs = base['train_seed'].to_list()
        print(f'[eval] positional pairing: baseline seeds {bs} matched by rank to each label\'s sorted seeds')
        if warned:
            print(f'[eval] WARNING: some labels have more seeds than the baseline ({n_base}); unmatched seeds got NaN gains')
    return df


def summarize(df):
    if not len(df):
        return pd.DataFrame()
    tpr_cols = [c for c in df.columns if c.startswith('tpr@')]
    gain_cols = [c for c in df.columns if c.startswith('gain_')]
    agg_spec = {'n_seeds': ('train_seed', 'nunique'),
                'auc_mean': ('best_auc', 'mean'),
                'auc_std': ('best_auc', 'std')}
    for c in tpr_cols:
        agg_spec[f'{c}_mean'] = (c, 'mean')
        agg_spec[f'{c}_std'] = (c, 'std')
    for c in gain_cols:
        agg_spec[f'{c}_mean'] = (c, 'mean')
        agg_spec[f'{c}_std'] = (c, 'std')
    return df.groupby('label').agg(**agg_spec).reset_index()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['geolife', 'porto', 'foursquare'])
    parser.add_argument('--attack-root', default=None,
                        help='default: attack_data/<dataset>')
    parser.add_argument('--labels', nargs='+', default=None,
                        help='eps labels to aggregate; default: auto-discover '
                             '(every folder except baseline)')
    parser.add_argument('--train-seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--gain-pairing', dest='gain_pairing', default='seed',
                        choices=['seed', 'positional'],
                        help="'seed': pair gains on identical train seeds; "
                             "'positional': pair sorted seed ranks (use when "
                             "baseline seeds differ from private seeds)")
    parser.add_argument('--attack-select', dest='attack_select', default='auc',
                        choices=['auc', 'per-metric'],
                        help="'auc': one strongest attack per scenario (by "
                             "|AUC-0.5|), its AUC and TPRs. 'per-metric': "
                             "each metric maximized over configs "
                             "independently (defender worst case).")
    args = parser.parse_args()

    root = args.attack_root or f'attack_data/{args.dataset}'
    labels = args.labels
    if labels is None:
        labels = sorted(d for d in os.listdir(root)
                        if os.path.isdir(os.path.join(root, d)) and d != 'baseline')

    df = collect(root, labels, args.train_seeds, select=args.attack_select)
    if not len(df):
        print('[eval] nothing to aggregate'); raise SystemExit(1)
    df = add_privacy_gain(df, pairing=args.gain_pairing)

    out = os.path.join(root, 'privacy_results.csv')
    df.to_csv(out, index=False)
    print(f'\n[eval] per-seed table -> {out}')
    print(df.to_string(index=False))
    print('\n[eval] averaged across training seeds:')
    print(summarize(df).to_string(index=False))