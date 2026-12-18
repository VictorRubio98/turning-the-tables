# Turning the Tables: Generating Individual Trajectories From Aggregate Mobility Tables Alone

Code of the paper. It builds aggregate tables from trips, trains generators that see only those tables, and evaluates
the trips they generate. The models in `train/` and `model/` read released tables, never individual trips. The only
exceptions are the reference model *Trips* (`baseline/`) and the evaluation.

## Names

| Paper | In the code | Made by |
|---|---|---|
| Markov | `A` | the tables, no training |
| Markov+T | `A_turn` | the tables, no training |
| RL | `B` (runs `B_fv_m_s<seed>`) | `train/rl.py` |
| RL+T | `B_turn` (runs `B_turn_m_s<seed>`, `B_turn_f2s1k<k>_s<seed>`) | `train/rl.py --turn_reward --turn_head` |
| RL+T_r | `B_turn_rw` (runs `B_turn_rw_m_s<seed>`) | `train/rl.py --turn_reward` |
| Trips | `T` (runs `T_s<seed>`, checkpoint `best.pt`) | `baseline/train_trips.py` |
| Trips, overfitted | `T_last` (same runs, checkpoint `last.pt`) | `baseline/train_trips.py` |
| Control: 10% copies | `A_planted` | `attack/run_routemia.py --plant 0.1` |

Configs: `<dataset>_v1_m.json` is the original grid with six time bins. `<dataset>_v1_f2s1_k<k>.json` has cells twice as
large, one time bin, and no entries below k (k = 0 keeps all the counts).

## Reproducing results

To obtain the results form the paper run:

    pip install -r requirements.txt
    sh scripts/run_all.sh porto cuda 
    sh scripts/run_all.sh geolife cuda 

This script does all of the steps for each dataset. All runs and results that already exist are skipped, so **remove `results/` and `runs/` first** to compute everything again.
Tables and figures are not made from this scripts. Go tot he next section to plot them.

## Tables and figures of the paper

The results in `results/` and the training logs in `runs/` are those of the paper, so these commands need no data. If you are running them without running first the `run_all.sh` script you will need to install the dependencies. Otherwise skip the first step:

    pip install -r requirements.txt
    python paper/make_tables.py      # Tables IV to IX   -> paper/tables/
    python paper/make_figures.py     # Figures 3, 4, 5   -> paper/figures/
    python paper/make_map.py         # Figure 2: needs the data and the checkpoint runs/geolife/B_turn_m_s0/ckpt_400.pt

| Paper | Results | Made by |
|---|---|---|
| Table IV, utility | `results.tsv` | `eval/evaluate.py` |
| Table V, turning behavior | `turns.tsv` | `eval/evaluate.py` |
| Table VI, RouteMIA | `routemia.tsv` | `attack/run_routemia.py` |
| Table VII, corridors | `corridors.tsv` | `eval/corridors.py` |
| Table VIII and Fig. 4, k-anonymity | `results.tsv`, `corridors.tsv` | `eval/evaluate.py`, `eval/corridors.py` |
| Table IX, RouteMIA with k-anonymity | `routemia.tsv` | `attack/run_routemia.py` |
| Fig. 3, training | `runs/*/train.log`, `turns.tsv` | `train/rl.py` |
| Fig. 5, corridors | `corridors.tsv` | `eval/corridors.py` |

## Data

The trips are not included due to the limitations of github, but they are available upon request to the authors. The code starts from trips that are already cleaned, put on the grid and divided, in `artifacts/<dataset>/seq_train.npz` (release part), `seq_val.npz` and `seq_test.npz`. Each file holds n trips:

| Array | Shape | Meaning |
|---|---|---|
| `cells` | (n, T) int | cell of each step, `row * nx + column`, rows from the south and columns from the west; -1 after the end |
| `length` | (n,) int | number of steps |
| `dep_min` | (n,) int | departure, in minutes after local midnight |
| `capped` | (n,) bool | trips that are used (GeoLife: at most five per repeated route; Porto: all) |
| `truncated` | (n,) bool | the trip was cut at the maximum length T |

T, the time step, the grid and its bounding box are in the configs. Two consecutive cells are at most `max_offset` cells
apart per axis. Other arrays in the files are ignored.

## Steps

`sh scripts/run_all.sh porto cuda` does all of them for one dataset. Runs and results that already exist are skipped, so
**remove `results/` and `runs/` first** to compute everything again.

1. **Tables.** `data/build_m.py` writes MOVE, START, END and DUR. `data/build_turn.py` writes TURN.
2. **Smoothing.** `eval/select_lambda.py` chooses the two smoothing constants on the validation part. The configs already
   have the chosen values.
3. **Training.** `train/rl.py` and `baseline/train_trips.py`, with five seeds. Their defaults are the settings of the paper.
4. **Evaluation.** `eval/evaluate.py` and `eval/corridors.py`: 10,000 trips for each of five sampling seeds, on the test part.
5. **Attack.** `attack/run_routemia.py`, with five attack seeds.

## Folders

`data/` builds the tables. `train/` has the release files, the reward and the RL training. `model/` has the policy.
`baseline/` has Trips. `eval/` has the evaluation. `attack/` has RouteMIA. `paper/` makes the tables and figures.

## Licence

MIT. `attack/routemia/` is a copy of the RouteMIA code of
[Sec-LSTM-TrajGAN](https://github.com/VictorRubio98/Sec-LSTM-TrajGAN), also MIT.
