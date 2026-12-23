"""Rebuild the order-flow prediction study. Run from the repository root: python run.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

teal, red, ink, gray = "#007C72", "#C65132", "#112F44", "#5D7384"
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.edgecolor":"#c7d4da","axes.labelcolor":gray,
    "xtick.color":gray,"ytick.color":gray,"text.color":ink,"axes.titlecolor":ink,
    "legend.frameon":False,"axes.grid":True,"axes.axisbelow":True,"grid.color":"#e5eced"})


def figure(title, ylabel):
    fig, ax = plt.subplots(figsize=(8.4,4.2),layout="constrained")
    ax.set_title(title, loc="left", pad=16, weight="bold", fontsize=14)
    ax.set_ylabel(ylabel)
    return fig, ax


def save(fig, ax, path):
    ax.legend(loc="best", fontsize=10)
    fig.savefig(path, dpi=155)
    plt.close(fig)

from src.flow import synthetic_tape, predict_flow

OUT = Path(__file__).resolve().parent / "outputs"


def write_environment(extra):
    import hashlib, json, platform
    import numpy, pandas
    info = {"python": platform.python_version(), "numpy": numpy.__version__,
            "pandas": pandas.__version__, "matplotlib": matplotlib.__version__}
    info.update(extra)
    (OUT / "environment.json").write_text(json.dumps(info, indent=2))


def run():
    OUT.mkdir(exist_ok=True)
    write_environment({"tape": "synthetic, 24000 events, seed 42, linked and null variants"})
    tape = synthetic_tape()
    stats, preds, coef = predict_flow(tape)
    control = predict_flow(synthetic_tape(linked=False))[0]
    perf = pd.concat([stats.assign(tape="linked"), control.assign(tape="null")])
    perf.to_csv(OUT / "summary.csv", index=False, float_format="%.10g")
    preds.to_csv(OUT / "predictions.csv", index=False, float_format="%.10g")
    coef.rename("standardized_coefficient").to_frame().to_csv(
        OUT / "weights.csv", float_format="%.10g")
    tape.head(100).assign(event_id=range(100)).to_csv(
        OUT / "tape_excerpt.csv", index=False, float_format="%.10g")
    fig, ax = figure("Synthetic test: signal vs. null control", "Directional accuracy (%)")
    for j, (model, c) in enumerate([("train_rate", gray), ("logit", teal)]):
        v = perf[(perf.model == model) & (perf.segment == "test")].accuracy * 100
        bars = ax.bar(np.arange(2) + .33 * (j - .5), v, width=.32, color=c,
                      label=["Majority class", "Logistic regression"][j])
        ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set_xticks([0, 1], ["Persistent flow + impact", "Independent price shocks"])
    ax.axhline(50, color=ink, ls="--", lw=1)
    ax.set_ylim(0, 75)
    save(fig, ax, OUT / "result.png")
    print(perf.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
