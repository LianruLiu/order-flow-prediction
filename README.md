# Order Flow Prediction

**Python · pandas · NumPy · scikit-learn · Matplotlib**

Does signed trade flow predict the next mid-price move? This study builds the
full pipeline - features, chronological splits, a majority-class baseline and a
null control - on a synthetic tape where the true dependence is known by
construction.

This is an AI-assisted educational reference implementation. The trades are
generated locally; there is no exchange data, broker connection, live
performance or competition entry.

## Result

On 4,799 held-out test labels, a standardized logistic regression reached
**55.39%** directional accuracy vs **48.95%** for the training-majority class,
with ROC AUC **0.569**. On the null control, where price shocks are independent
of flow, accuracy fell to **49.32%** - the pipeline finds the dependence that
was deliberately embedded and does not invent one where none exists. No
real-market edge or execution profit is inferred.

## Method

- Synthetic tape: a two-state hidden pressure flips with probability 6.5% per
  event; the aggressor matches the pressure with 72% probability; size is
  uniform from 1 to 10; the mid-price then moves one tick in the aggressor's
  direction with 76% probability, or 50% in the null control.
- Predictors are executed signed-volume imbalance over the latest 1, 5 and 20
  events. They never access hidden pressure, future signs or fill randomness;
  tests verify features and validation predictions are unchanged when later
  events are altered.
- The model is fitted on the first 60% only; the next 20% is validation and the
  final 20% a chronological test. Last events in each split are removed so
  labels cannot cross boundaries. Splits use row positions, not inherited CSV
  row IDs.
- Metrics, forecasts and standardized coefficients are in
  [outputs/summary.csv](outputs/summary.csv),
  [outputs/predictions.csv](outputs/predictions.csv) and
  [outputs/weights.csv](outputs/weights.csv).

## Using real data

`src.flow.load_tape()` accepts a CSV with columns `event_id,side,size,mid`:
one instrument, one continuous session, unique increasing integer event IDs,
side +1 for buyer-initiated and -1 for seller-initiated trades, absolute
positive size, and mid measured **after this trade but before the next event**.
The classifier excludes unchanged next-event mids, so its target is conditional
on a price move. Do not substitute quote-update counts for signed volume.
Trade-volume imbalance here is simpler than full order-book event imbalance
(see Cont, Kukanov and Stoikov, *The Price Impact of Order Book Events*).

## Reproduce

Use Python 3.12. From this directory, in a fresh virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
`run.py` refreshes `outputs/` (CSVs, `result.png`, and `environment.json`). The
figure is regenerated locally rather than checked in.

## Suggested extension

Refit with verified aggressor flags, time-aligned quotes and a fresh test
session.
