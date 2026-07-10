# Score-Matrix Pilot (K80 edition)

Measures, on real Kaggle data at zero cost, the four claims the integration document makes:
additivity of E(a, D), data-value transfer through a cheap anchor, the ensemble-across-data-states
dividend, and prior-guided search beating uninformed search on cost.

## 0. K80 reality (do this first, 10 minutes)
```bash
nvidia-smi        # expect driver 470.x (last Kepler branch). Each K80 card = TWO 12GB devices.
```
K80 is compute capability 3.7: **PyTorch 2.x wheels will not run on it.** Pin the environment:
```bash
conda create -n pilot python=3.10 -y && conda activate pilot
pip install torch==1.12.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install pandas scikit-learn lightgbm pyyaml requests matplotlib scipy kaggle
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```
If `cuda.is_available()` is False (driver too old / no permissions), everything still runs:
only the `mlp_svd` row uses torch and it falls back to CPU automatically. fp32 only; no AMP on Kepler.
Shared box etiquette: run inside `tmux`, one worker per device, ask the admin before saturating all dies.

## 1. Data
```bash
mkdir -p data/spooky && cd data/spooky
kaggle competitions download -c spooky-author-identification && unzip -o '*.zip' && cd ../..
```
(Accept the competition rules on the Kaggle website first or the download 403s.)

## 2. RULES GATE (manual, once)
Open the spooky competition rules page. Confirm public external data is permitted (the three
authors are public domain on Project Gutenberg). Then and only then set
`external_data_confirmed_legal: true` in `configs/grid_spec_spooky.yaml`.
The runner hard-refuses external columns until you do. External sentences are 8-gram-deduped
against test.csv automatically; validation folds are built from original rows only and the
split hash is pinned at `out/spooky_val.sha256`.

## 3. Run the grid (one worker per K80 die; resumable, atomic per cell)
```bash
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i tmux new -d -s w$i \
    "python src/run_grid.py --spec configs/grid_spec_spooky.yaml --shard $i/4"
done
tail -f out/spooky_results.csv
```
5 rows x 7 columns x 3 seeds = 105 cells; most are 10-90 s on this data. Expect the full grid
in well under an hour wall-clock across 4 workers. Kill/restart freely: finished cells are skipped.

## 4. Priors (Sarvam, 35 cached calls)
```bash
export SARVAM_API_KEY=...     # dashboard.sarvam.ai; endpoint/model overridable via
                               # SARVAM_BASE_URL / SARVAM_MODEL if the default differs
python src/priors_sarvam.py --spec configs/grid_spec_spooky.yaml
```

## 5. Replay + figure
```bash
python src/replay.py  --spec configs/grid_spec_spooky.yaml --n-sim 1000
python src/analyze.py --spec configs/grid_spec_spooky.yaml
# -> out/spooky_figure.png  + a summary block printed for the email
```

## 6. The control task (predicted zero)
Copy the spec, point it at `detecting-insults-in-social-commentary`, keep only in-place columns
(clean/dedup/rebalance; no external column exists worth adding, which is the point), rows
{anchor, tfidf_lr, lgbm_svd}. Expected result: g(D) spread near zero, matching DataMaster's
measured 0% on this task. A confirmed predicted zero is the strongest panel in the set.

## What this is and is not
It is the evidence layer under the integration document: the first direct measurement of the
(algorithm, data) score matrix's structure. It is not MLE-Bench at scale, not vision, and small
tasks may flatter additivity somewhat; say both limits before he asks. Publish the CSVs and the
figure in a public repo and send five lines of numbers, nothing more.
