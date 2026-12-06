import numpy as np
import pandas as pd


def history_frame(resolved_traces):
    rows = []
    for t in resolved_traces:
        o = t["outcome"]["actual_outcome"]
        rows.append(
            {
                "i": len(rows),
                "case_id": t["case_id"],
                "trace_id": t["trace_id"],
                "decision": t["decision"]["label"],
                "risk": t["uncertainty"]["risk_mean"],
                "confidence": t["decision"]["confidence"],
                "predicted": t["decision"]["predicted_outcome"],
                "actual": o,
                "result": t["attribution"]["result"],
                "correct": int(t["decision"]["predicted_outcome"] == o),
                "brier": (t["uncertainty"]["risk_mean"] - (1.0 if o == "PROBLEM" else 0.0)) ** 2,
                "state_version": t["model_state_version"],
            }
        )
    return pd.DataFrame(rows)


def reliability_table(df, bins=5):
    if df.empty:
        return pd.DataFrame(columns=["bin", "mean_predicted", "observed_rate", "count"])
    edges = np.linspace(0, 1, bins + 1)
    y = (df["actual"] == "PROBLEM").astype(float)
    idx = np.clip(np.digitize(df["risk"], edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum():
            rows.append(
                {
                    "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
                    "mean_predicted": float(df["risk"][m].mean()),
                    "observed_rate": float(y[m].mean()),
                    "count": int(m.sum()),
                }
            )
    return pd.DataFrame(rows)


def expected_calibration_error(df, bins=5):
    t = reliability_table(df, bins)
    if t.empty:
        return float("nan")
    return float((t["count"] * (t["mean_predicted"] - t["observed_rate"]).abs()).sum() / t["count"].sum())


def rolling(df, col, window=30):
    return df[col].rolling(window, min_periods=max(5, window // 4)).mean()
