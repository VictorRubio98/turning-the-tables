import os
import math
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import random_split
import sklearn.metrics as metrics

from datasets import SyntheticDataset, TrajectoryDataset
from knn import PyNN
from pca import PCA
from evaluations import calculateAdv, membership_metrics


def log(msg):
    print(f'[{datetime.now().strftime("%H:%M:%S")}]: {msg}', flush=True)


parser = argparse.ArgumentParser()
parser.add_argument('--gene', required=True, help='synthetic matrix (.data)')
parser.add_argument('--real', required=True, help='member matrix (.data, training split)')
parser.add_argument('--neg', required=True, help='non-member matrix (.data, test split)')
parser.add_argument('--out', required=True, help='directory for predictions (.pt) and ROC images')
parser.add_argument('-v', '--var', default=0.99, type=float,
                    help='Desired cumulative variance of the PCA')
parser.add_argument('-d', '--dist', default='euc', choices=['euc', 'max', 'cab', 'sqd'], type=str)
parser.add_argument('-k', default=2, type=int, help='Number of neighbors')
parser.add_argument('--attack-seed', dest='attack_seed', default=0, type=int,
                    help='Seed for splits and subsampling (0 = unseeded). Fixes the '
                         'member/non-member subsample per attack seed.')
parser.add_argument('--cap', default=0, type=int,
                    help='Cap the attack size: at most CAP non-members and CAP members '
                         'enter the attack (seeded subsample). 0 = no cap. Keeps runtime '
                         'bounded on large splits (e.g. Porto: 100k members).')
parser.add_argument('--syn-cap', dest='syn_cap', default=0, type=int,
                    help='Cap the synthetic set the attacker uses (seeded subsample, '
                         '0 = all). Bounds the kNN constellation size.')
parser.add_argument('--save-roc', dest='save_roc', action='store_true',
                    help='Save the training-ROC plot (needs matplotlib; off by default '
                         'for headless sweep runs).')
opt = parser.parse_args()

split_gen = torch.Generator()
rng = np.random.RandomState(opt.attack_seed if opt.attack_seed else None)
if opt.attack_seed:
    split_gen.manual_seed(opt.attack_seed)


def load_matrix(path):
    return torch.Tensor(pd.read_csv(path, sep=' ', header=None).values)


def seeded_subsample(t, cap):
    if cap and len(t) > cap:
        idx = torch.from_numpy(rng.choice(len(t), cap, replace=False))
        return t[idx]
    return t


log('Loading data...')
data_negative = seeded_subsample(load_matrix(opt.neg), opt.cap)
data_synthetic = seeded_subsample(torch.unique(load_matrix(opt.gene), dim=0), opt.syn_cap)
data_positive = seeded_subsample(torch.unique(load_matrix(opt.real), dim=0), opt.cap)

negative = TrajectoryDataset(data_negative, torch.zeros(len(data_negative)))
synthetic = SyntheticDataset(data_synthetic)
positive = TrajectoryDataset(data_positive, torch.ones(len(data_positive)))

# splits: half the synthetic set = constellation, half = proxy members for calibration; negatives split into calibration/test halves; a matching number of true members forms the balanced test set
synthetic_1, synthetic_2 = random_split(
    synthetic, [math.floor(0.5 * len(synthetic)), math.ceil(0.5 * len(synthetic))],
    generator=split_gen)
negative_train, negative_test = random_split(
    negative, [math.ceil(0.5 * len(negative)), math.floor(0.5 * len(negative))],
    generator=split_gen)
n_pos_test = min(math.ceil(0.5 * len(negative)), len(positive))
positive_test, _ = random_split(
    positive, [n_pos_test, len(positive) - n_pos_test], generator=split_gen)

training_dataset = TrajectoryDataset(
    torch.cat([synthetic_2.dataset[synthetic_2.indices],
               negative_train.dataset[negative_train.indices][0]]),
    torch.cat([torch.ones(len(synthetic_2)), torch.zeros(len(negative_train))]))

positive_test_data = positive_test.dataset[positive_test.indices][0]
testing_dataset = TrajectoryDataset(
    torch.cat([negative_test.dataset[negative_test.indices][0], positive_test_data]),
    torch.cat([torch.zeros(len(negative_test)), torch.ones(len(positive_test_data))]))
all_data = testing_dataset.data

# PCA fit on synthetic data only 
pca = PCA()
pca.perform_svd(data_synthetic)
n_comp = pca.get_n_components(opt.var)
log(f'Number of components for a variance of {opt.var} is: {n_comp}')

training_pca = pca.apply(training_dataset.data, n_comp)
testing_pca = pca.apply(testing_dataset.data, n_comp)
constellation_pca = pca.apply(synthetic_1.dataset[synthetic_1.indices], n_comp)

training_dataset = TrajectoryDataset(training_pca, training_dataset.labels)
testing_dataset = TrajectoryDataset(testing_pca, testing_dataset.labels)

K = opt.k
if K > len(constellation_pca):
    K = len(constellation_pca)
    log(f'Exceeded maximum number of neighbours, new K is: {K}')

knn = PyNN(opt.dist)
knn.fit(constellation_pca)

y_test = testing_dataset.labels

test_dist, _, _ = knn.predict(testing_dataset, K)
score = (-test_dist.mean(dim=1)).cpu().numpy()

m = membership_metrics(y_test.cpu().numpy(), score)
auc = m['auc']

os.makedirs(opt.out, exist_ok=True)

# filename keyed on AUC (primary metric) instead of the retired advantage
file_path = f'k{opt.k}_{opt.dist}_as{opt.attack_seed}_comp{n_comp}_auc{auc:.4f}'

existing = [p[:len(file_path)] for p in os.listdir(opt.out)]
i = sum(1 for p in existing if p == file_path)

torch.save({'score': torch.as_tensor(score),
            'y_true': y_test.cpu(),
            'metrics': m,
            'config': {'attack_model': 'none', 'k': K, 'dist': opt.dist,
                        'n_comp': int(n_comp), 'attack_seed': opt.attack_seed}},
            os.path.join(opt.out, f'{file_path}_{i}.pt'))

tpr_str = ' '.join(f'{key}={m[key]:.4f}'
                    for key in m if key.startswith('tpr@'))
log(f'Saving file as: {os.path.join(opt.out, f"{file_path}_{i}.pt")}')
print(f'RESULT auc={auc:.6f} {tpr_str} attack=none k={K} dist={opt.dist} '
        f'comp={n_comp} attack_seed={opt.attack_seed} n={m["n"]}', flush=True)

if opt.save_roc:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fpr, tpr, _ = metrics.roc_curve(y_test.cpu().numpy(), score)
    plt.figure()
    plt.plot(fpr, tpr, 'b', label=f'AUC = {auc:.3f}')
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xscale('log')  # log-x highlights the low-FPR regime (Carlini et al.)
    plt.xlim([1e-4, 1]); plt.ylim([0, 1])
    plt.xlabel('False Positive Rate (log)'); plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right'); plt.title('Membership ROC (log-x)')
    plt.savefig(os.path.join(opt.out, f'{file_path}_roc_{i}.png'))
    plt.close()
