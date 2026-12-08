"""Paired held-out comparison and separately reported live verification logs."""
import json
import pandas as pd
import streamlit as st

from config import COMPARISON_REPORT_PATH, MODEL_PATHS, PAIRED_DATA_DIR
from core.database import get_logs_df, init_db
from core.dataset import load_dataset
from core.state import init_session_state

st.set_page_config(page_title="Evaluate", layout="wide")
init_db()
init_session_state()
st.title("Evaluate the Contribution of Estimated Depth")
st.subheader("Same-sample held-out comparison")
if COMPARISON_REPORT_PATH.exists():
    try:
        report = json.loads(COMPARISON_REPORT_PATH.read_text(encoding="utf-8"))
        st.caption(f"Run {report['run_id']} | {report['created_at']}")
        _, current_fingerprint = load_dataset(PAIRED_DATA_DIR)
        if current_fingerprint != report["dataset_sha256"]:
            st.warning("The dataset has changed since this report was produced. These results describe the saved dataset snapshot.")
        rows, attack_rows = [], []
        for mode, result in report["models"].items():
            rows.append({"mode": mode, "threshold": result["threshold"], **result["test"],
                         "classifier_mean_ms": result["classifier_mean_ms"]})
            for attack, counts in result["by_attack"].items():
                attack_rows.append({"mode": mode, "presentation": attack, **counts})
        st.dataframe(pd.DataFrame(rows), width="stretch")
        st.caption("Rates are fractions (0.10 = 10%). Attack acceptance: spoof samples classified as live. Genuine rejection: live samples classified as spoof. Lower is better. These are sample-level classifier results, not completed authentication outcomes.")
        st.dataframe(pd.DataFrame(attack_rows), width="stretch")
        st.caption(report["latency_scope"])
        st.info("The RGB-only live path skips MiDaS. Compare live processing latency separately to assess the full cost of depth estimation. Similar frames are correlated; sample counts are not independent trial counts.")
        baseline = report["models"]["rgb"]["test"]["balanced_error_rate"]
        combined = report["models"]["rgb_depth"]["test"]["balanced_error_rate"]
        difference = baseline - combined
        if difference > 0:
            st.write(f"On this held-out dataset, adding estimated depth reduced balanced error by {difference * 100:.2f} percentage points. This does not establish general reliability or statistical significance.")
        elif difference < 0:
            st.write(f"On this held-out dataset, adding estimated depth increased balanced error by {-difference * 100:.2f} percentage points.")
        else:
            st.write("On this held-out dataset, adding estimated depth did not change balanced error.")
        st.caption("Thresholds were chosen on validation data. Do not use this test report to tune models and then claim the same test set is unseen.")
        st.download_button("Download comparison report", json.dumps(report, indent=2),
                           "comparison.json", "application/json")
        st.download_button("Download paired test predictions",
                           pd.DataFrame(report["predictions"]).to_csv(index=False),
                           "test_predictions.csv", "text/csv")
        with st.expander("Split subjects and sample counts"):
            st.json({s: {"subjects": report["split_subjects"][s], "samples": len(files)}
                     for s, files in report["split_files"].items()})
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not read comparison: {exc}")
else:
    st.info("Collect paired samples and train all three models to generate this comparison.")

st.subheader("Completed live verification attempts")
df = get_logs_df()
if df.empty:
    st.info("No verification attempts logged yet.")
else:
    # Legacy frame logs are retained but excluded from the new attempt-level analysis.
    current = df[df["verification_id"].notna()].copy()
    st.caption("One row per completed verification. Legacy logs remain in the export but are excluded below. Live attempts are not the paired controlled test above.")
    if not current.empty:
        grouped = current.groupby(["model_mode", "model_run_id"], dropna=False)
        rows = []
        for (mode, run), group in grouped:
            known = group[group["attack_type"].notna()]
            attacks = known[known["attack_type"] != "live"]
            genuine = known[known["attack_type"] == "live"]
            rows.append({"mode": mode, "run": run, "attempts": len(group),
                         "unverified": int((group["decision"] == "UNVERIFIED").sum()),
                         "mean_frame_processing_ms": group["latency_ms"].mean(),
                         "labeled_attacks": len(attacks),
                         "attacks_granted": int((attacks["decision"] == "GRANTED").sum()),
                         "attack_access_rate": (attacks["decision"] == "GRANTED").mean() if len(attacks) else None,
                         "labeled_live": len(genuine),
                         "live_not_granted_rate": (genuine["decision"] != "GRANTED").mean() if len(genuine) else None})
        st.dataframe(pd.DataFrame(rows), width="stretch")
        st.caption("Live-not-granted includes unknown identities, liveness failures and unverified attempts; use enrolled people when measuring genuine-user rejection. Frame timing excludes camera startup and periods with no detected face; it is not camera FPS or total verification time.")
        typed = current[current["attack_type"].notna()]
        if not typed.empty:
            st.dataframe(typed.groupby(["model_mode", "model_run_id", "attack_type", "decision"]).size()
                         .rename("attempts").reset_index(), width="stretch")
        labeled = current[current["gt_identity_correct"].isin(["Yes", "No"])]
        if not labeled.empty:
            st.metric("User-labeled identity decision accuracy",
                      f"{(labeled['gt_identity_correct'] == 'Yes').mean():.1%}")
    with st.expander("All logs, including legacy rows"):
        st.dataframe(df, width="stretch")
    st.download_button("Download all logs", df.to_csv(index=False), "auth_logs.csv", "text/csv")
