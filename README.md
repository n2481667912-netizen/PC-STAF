# PC-STAF

Physically constrained spatiotemporal adaptive forecasting framework for horizontal displacement in intermittently monitored foundation pits

## Reproduce the tables

Run from the repository root with 64-bit Python 3.13 and the bundled forecasts and model weights.

```bash
python -m pip install -r requirements.txt
python run.py --workers 6
```

Results are saved in [Study/tables/](Study/tables/).

## Optional retraining

Use a separate working copy with an empty `Study/results/` directory.

```bash
# Python 3.13 with the dependencies above
python Study/train.py GRU_replay

# Separate Python 3.12.10 environment, CPU
python -m pip install numpy==1.26.4 torch==2.8.0
python Study/train.py LSTM
python Study/train.py Transformer

# Back in the Python 3.13 environment
python run.py --workers 6
```
