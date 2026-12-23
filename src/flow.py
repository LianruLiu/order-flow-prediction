"""Next mid-price direction from past signed trade volume."""
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def synthetic_tape(n=24000, seed=42, linked=True):
    """Each event: aggressor trades, then the reference mid moves one tick.
    Persistent hidden buy/sell pressure creates structure ON PURPOSE.
    No future event is observable by the strategies. queue_u is for fills only.
    """
    rng = np.random.default_rng(seed)
    hidden = np.cumprod(np.where(rng.random(n) < .065, -1, 1))
    side = hidden * np.where(rng.random(n) < .72, 1, -1)
    size = rng.integers(1, 11, n)
    move = side * np.where(rng.random(n) < (.76 if linked else .5), 1, -1)
    return pd.DataFrame({"side":side, "size":size, "mid":10000+move.cumsum(),
                         "queue_u":rng.random(n)})


def load_tape(path):
    """For prediction only. Input is one instrument and one continuous session."""
    d = pd.read_csv(path)
    if not d.event_id.is_monotonic_increasing or not d.event_id.is_unique:
        raise ValueError("Need unique increasing event_id in execution order")
    d = d[["side","size","mid"]].reset_index(drop=True)
    if not d.side.isin([-1,1]).all() or (d[["size","mid"]] <= 0).any().any() or not np.isfinite(d).all().all():
        raise ValueError("Invalid side, size or mid")
    return d


def flow_features(tape, windows=(1,5,20)):
    # Signed trade imbalance, distinct from resting bid/ask queue imbalance.
    signed = tape.side * tape["size"]
    return pd.DataFrame({f"flow_{w}": signed.rolling(w).sum()/tape["size"].rolling(w).sum()
                         for w in windows})


def predict_flow(tape, windows=(1,5,20)):
    # Chronological boundaries use row positions rather than inherited CSV row IDs.
    if not tape.index.is_monotonic_increasing or not tape.index.is_unique:
        raise ValueError("Events must be sorted with a unique increasing index")
    tape = tape.reset_index(drop=True)
    x = flow_features(tape, windows)
    future = tape.mid.shift(-1) - tape.mid
    target = (future > 0).astype(int)
    n = len(tape)
    stats, preds = [], []
    # Fit once on 60%. Drop boundary labels and ties. Report 20% + 20%.
    segments = [("train",0,3*n//5),("validation",3*n//5,4*n//5),("test",4*n//5,n)]
    for label, lo, hi in segments:
        used = (x.index >= lo) & (x.index < hi-1) & x.notna().all(axis=1) & future.ne(0)
        X, y = x.loc[used], target.loc[used]
        if y.nunique() != 2:
            raise ValueError("Each segment needs both directions")
        if label == "train":
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            model.fit(X, y)
            base = y.mean()
            continue
        p = model.predict_proba(X)[:, 1]
        preds.append(pd.DataFrame({"segment":label, "event":X.index, "p_up":p,
                                   "actual_up":y.to_numpy(), "train_rate":base}))
        for name, prob in [("train_rate",np.full(len(y),base)),("logit",p)]:
            stats.append([label,name,len(y),((prob>=.5)==y).mean(),roc_auc_score(y,prob),log_loss(y,prob)])
    report = pd.DataFrame(stats, columns=["segment","model","n","accuracy","auc","log_loss"])
    return report, pd.concat(preds, ignore_index=True), pd.Series(model[-1].coef_[0], index=x.columns)
