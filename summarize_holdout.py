from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

root = Path("results/final_holdout")
out = root / "summary"
out.mkdir(parents=True, exist_ok=True)

files = sorted(root.glob("holdout*/evaluation/*/count_metrics.csv"))
assert len(files) == 2, "Expected two holdout evaluations"

df = pd.concat(
    [pd.read_csv(f) for f in files],
    ignore_index=True
)

df.to_csv(out / "per_clip_metrics.csv", index=False)

rows = []

for (method, scope), g in df.groupby(["method", "scope"]):
    g = g[g.evaluated_frames > 0]
    n = g.evaluated_frames.sum()

    if n == 0:
        continue

    w = g.evaluated_frames

    rows.append({
        "method": method,
        "scope": scope,
        "evaluated_frames": n,
        "mae": np.average(g.mae, weights=w),
        "rmse": np.sqrt(np.average(g.rmse**2, weights=w)),
        "exact_count_accuracy_pct": np.average(
            g.exact_count_accuracy_pct, weights=w
        ),
        "overestimated_frames": g.overestimated_frames.sum(),
        "underestimated_frames": g.underestimated_frames.sum()
    })

pooled = pd.DataFrame(rows)
pooled.to_csv(out / "pooled_metrics.csv", index=False)

labels = {
    "zero_count_baseline": "Zero Baseline",
    "two_frame": "Two-Frame",
    "state_machine": "State Machine",
    "multi_frame_trend": "Multi-Frame",
    "hybrid_motion": "Hybrid (Ours)"
}

plots = [
    ("all_frames", "mae", "MAE", "mae.png"),
    ("all_frames", "rmse", "RMSE", "rmse.png"),
    ("all_frames", "exact_count_accuracy_pct", "Accuracy (%)", "accuracy.png"),
    ("non_empty_queue", "mae", "Non-Empty Queue MAE", "non_empty_mae.png")
]

for scope, metric, title, filename in plots:
    g = pooled[pooled.scope == scope].set_index("method")
    g = g.reindex(labels.keys())

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        list(labels.values()),
        g[metric],
        color=["#999999", "#4472C4", "#70AD47", "#ED7D31", "#7030A0"]
    )

    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_title("Holdout Evaluation - Preliminary")
    ax.set_ylabel(title)
    ax.tick_params(axis="x", rotation=15)
    ax.margins(y=0.15)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=300)
    plt.close(fig)

print(pooled.round(4).to_string(index=False))
print("Holdout summary and four plots saved.")
