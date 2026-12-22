from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("results/final_dev")
out = root / "summary"
out.mkdir(parents=True, exist_ok=True)

files = sorted(root.glob("dev*/evaluation/*/count_metrics.csv"))
assert len(files) == 3, "Expected three development clips"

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
        "mae": (g.mae * w).sum() / n,
        "rmse": np.sqrt((g.rmse**2 * w).sum() / n),
        "accuracy_pct": (
            g.exact_count_accuracy_pct * w
        ).sum() / n,
        "overestimated_frames":
            g.overestimated_frames.sum(),
        "underestimated_frames":
            g.underestimated_frames.sum()
    })

summary = pd.DataFrame(rows)
summary.to_csv(out / "pooled_metrics.csv", index=False)

print(summary.round(4).to_string(index=False))

labels = {
    "zero_count_baseline": "Zero baseline",
    "two_frame": "Two-frame",
    "state_machine": "State machine",
    "multi_frame_trend": "Multi-frame",
    "hybrid_motion": "Hybrid"
}

order = list(labels)

plots = [
    ("all_frames", "mae", "Development MAE", "MAE", "mae"),
    ("all_frames", "rmse", "Development RMSE", "RMSE", "rmse"),
    ("all_frames", "accuracy_pct", "Exact Count Accuracy",
     "Accuracy (%)", "accuracy"),
    ("non_empty_queue", "mae", "MAE on Non-empty Queues",
     "MAE", "non_empty_mae")
]

for scope, metric, title, ylabel, filename in plots:
    g = summary[summary.scope == scope]
    g = g.set_index("method").reindex(order)

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        [labels[m] for m in order],
        g[metric],
        color=["#9CA3AF", "#64748B", "#64748B",
               "#64748B", "#2563EB"]
    )

    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.margins(y=0.15)

    fig.tight_layout()
    fig.savefig(out / f"{filename}.png", dpi=300)
    plt.close(fig)

print("\nAll development graphs saved to:", out)
