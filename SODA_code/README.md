# SODA: code for "When the Last Holder Leaves: Orphaned Task Forgetting Under Client Churn and Its Data Free Protection at the Server"

This folder reproduces every experiment, table and figure of the paper. Everything runs on CPU;
each run writes one JSON file, and every runner skips runs whose file already exists, so an
interrupted job can simply be started again.

## 1. Setup

Python 3.10 or newer.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python download_data.py            # CIFAR-10/100, Tiny-ImageNet, ImageNet ResNet-50 weights (about 0.6 GB)
```

All locations are in `paths.py`: `data/`, `features/`, `results/`, `figures/data/`, `figures/pdf/`
inside this folder. Set the environment variable `SODA_ROOT` to put them elsewhere.

## 2. Frozen features (once)

Images pass once through the frozen ImageNet ResNet-50 at 160 x 160 pixels; the 2048 features are
L2 normalised and stored in `features/`.

```bash
python extract_features.py resnet50 160 c100
python extract_features.py resnet50 160 c10
python extract_tin.py                                  # Tiny-ImageNet
```

On a CPU this takes about 30 minutes per CIFAR set and 1.5 hours for Tiny-ImageNet (minutes on a GPU).

## 3. Experiments

`run_all.py` and `run_v4.py` take job groups as arguments and run them with `NWORK` worker
processes (one thread each). Results go to `results/<group>/<name>_s<seed>.json`.

```bash
NWORK=2 python run_all.py E1 E2 E3 E4 E5
NWORK=2 python run_v4.py CNN V4 E3X E2X V8E3 V8E2 V8TIN V8CG V8K V9 V9S
```

| Group | Script | What it runs | Used in the paper |
|---|---|---|---|
| E1 | run_all | controlled orphaning of a probe task, retained share rho in {0, 0.1, 0.2, 0.3, 0.5} | Fig. 3, Sec. V B |
| E2, E2X, V8E2 | run_all / run_v4 | random departures, Dirichlet splits, 10 seeds, 8 methods | Fig. 2, Sec. V C |
| E3, E3X, V8E3, V9, V9S | run_all / run_v4 | stream scenario on CIFAR-100 and CIFAR-10, all methods, seeds 0 to 9 | Table II, Fig. 4 |
| V8TIN, V9, V9S | run_v4 | stream scenario on Tiny-ImageNet, seeds 0 to 9 | Table II, Fig. 4 |
| V8CG | run_v4 | CGoFed relaxation sweep (seed tuning) | Sec. V A |
| V8K | run_v4 | half strength serving calibration | Sec. V D |
| E4 | run_all | ablation of SODA on CIFAR-100 | Sec. V J |
| E5 | run_all | detection window W under partial participation | Sec. V J |
| CNN | run_v4 | small convolutional network trained end to end on raw CIFAR-100 | Table III, Sec. V E |
| V4 | run_v4 | detection with 100 multi class clients (partial participation, secure aggregation, noise), Dirichlet clients, temporary churn, optimizer and activation audit, RA-SODA | Fig. 5, Tables IV, V, VI |

Approximate compute for everything: 150 to 200 CPU core hours. Single runs can be started directly,
for example

```bash
python fcl_churn.py --cfg '{"method":"soda","dataset":"c100","seed":0}' --out results/test.json
```

Methods (`method` in the configuration): `fedavg`, `fedrs`, `lga`, `cgofed`, `dfreplay`, `soda`,
and the SODA options `replay_orph` (SODA-R), `replay_act` with `align_pow="auto"` (SODA-R+),
`method="sodaE"` (SODA-E), `hid="anchor"` with `lam=0.01` (SODA-H), `method="rasoda"` in `fl4.py` (RA-SODA). The exact
configuration of every run is stored in its result file under `cfg`.

## 4. Tables and figures

Run in this order (later scripts overwrite older versions of the same table or figure):

```bash
python analyze.py                  # E1 curves and fits, E2 rows, E3 curves, E4, E5 summaries
python analyze4.py                 # Tables IV and V, detection and Dirichlet summaries
python make_tables.py              # ablation numbers (Sec. V J)
python make_tables6.py             # Table VI (optimizers) and Table III (trainable network)
python make_figs.py                # Fig. 3 data
python make_figs4.py               # Fig. 5 data
python make_figs6.py               # Fig. 2(a) data
python make_v8.py                  # Table II, paired tests, Fig. 2(b) and Fig. 4 data
python render_figures.py           # all figures to figures/pdf/
python check_theory.py             # numerical check of Proposition 1 and Corollary 1
```

Tables are written as LaTeX to `results/table_*.tex`; the paired tests and summary numbers quoted
in the text are printed by `make_v8.py` and stored in `results/V8_summary.json`.

## 5. Files

| File | Content |
|---|---|
| `fcl_churn.py` | simulator on frozen features: clients, churn scenarios, FedAvg, baselines, SODA and its variants, evaluation |
| `fcl_cnn.py` | the same with a convolutional network trained end to end |
| `fl4.py` | generalised simulator: multi class clients, partial participation, secure aggregation, noise, optimizers, RA-SODA |
| `run_all.py`, `run_v4.py` | resumable runners with all job groups |
| `extract_features.py`, `extract_tin.py` | frozen ResNet-50 features |
| `analyze*.py`, `make_*.py` | tables, statistics and figure data |
| `render_figures.py` | figure rendering |
| `download_data.py`, `paths.py`, `requirements.txt` | setup |

Seeds: the class order is fixed (seed 1993); the run seed sets the partition, departure times and
initialisation. Results can differ in the last digit across hardware and library versions.
