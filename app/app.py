"""Real-time, interactive, and user-friendly Streamlit dashboard for Credit Card Fraud Detection.

Features:
- Live real-time transaction streaming with pause/resume, speed control, manual single screen, and fraud injection.
- Instant single transaction calculator with interactive sliders/inputs and live feedback.
- Persistent SQLite database storage for all streamed events and checks, with dedicated history & audit logs.
- Plain-English risk explanations and feature drift insights.
- Comprehensive model performance, confusion matrix, and batch CSV screener.
"""

from datetime import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    DATASET_INSTRUCTIONS,
    DATA_PATH,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    OUTPUT_DIR,
)
from src.evaluate import has_probability, load_metrics
from src.predict import load_bundle, predict_batch, predict_transaction
from src.database import init_db, save_stream_event, save_instant_check, load_transaction_history, load_instant_history

st.set_page_config(
    page_title="Credit Card Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.1rem; padding-bottom: 2.2rem; max-width: 1280px;}
    .hero-banner {
        background: linear-gradient(135deg, #0F2942 0%, #0B6E4F 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 6px 20px rgba(15, 41, 66, 0.15);
    }
    .hero-title {font-size: 1.65rem; font-weight: 800; margin: 0; letter-spacing: 0.01em;}
    .hero-sub {font-size: 0.96rem; opacity: 0.94; margin-top: 0.3rem;}
    .verdict-card {
        padding: 1.1rem 1.35rem;
        border-radius: 12px;
        margin-bottom: 0.85rem;
        box-shadow: 0 3px 12px rgba(0, 0, 0, 0.05);
    }
    .verdict-low {background: #E8F5E9; color: #1B5E20; border: 2px solid #2E7D32;}
    .verdict-mid {background: #FFF8E1; color: #8D5A00; border: 2px solid #F9A825;}
    .verdict-high {background: #FFEBEE; color: #B71C1C; border: 2px solid #C62828;}
    .verdict-heading {font-size: 1.3rem; font-weight: 800; margin-bottom: 0.3rem;}
    .verdict-detail {font-size: 0.95rem; line-height: 1.5;}
    .stream-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .pill-live {background: #E8F5E9; color: #1B5E20; border: 1px solid #2E7D32;}
    .pill-paused {background: #ECEFF1; color: #37474F; border: 1px solid #90A4AE;}
    .interactive-card {
        background: #FFFFFF;
        padding: 1.2rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def show_image(path: Path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Chart not found: {path.name}. Run `python main.py` to create it.")


@st.cache_data(show_spinner=False)
def class_statistics(path_text: str, modified: float) -> dict:
    del modified
    classes = pd.read_csv(path_text, usecols=["Class"])
    classes.columns = [str(column).strip().strip('"') for column in classes.columns]
    fraud = int((classes["Class"] == 1).sum())
    legitimate = int((classes["Class"] == 0).sum())
    total = int(len(classes))
    return {
        "total": total,
        "legitimate": legitimate,
        "fraud": fraud,
        "fraud_percentage": (fraud / total * 100) if total else 0.0,
    }


@st.cache_resource(show_spinner=False)
def cached_bundle(path_text: str, modified: float) -> dict:
    del modified
    return load_bundle(Path(path_text))


@st.cache_data(show_spinner=False)
def cached_sample_pool(path_text: str, modified: float) -> dict:
    del modified
    legit_chunks = []
    fraud_chunks = []
    legit_needed = 600
    with pd.read_csv(path_text, chunksize=50_000) as reader:
        for chunk in reader:
            chunk.columns = [str(column).strip().strip('"') for column in chunk.columns]
            fraud_part = chunk.loc[chunk["Class"] == 1]
            if not fraud_part.empty:
                fraud_chunks.append(fraud_part)
            if legit_needed > 0:
                legit_part = chunk.loc[chunk["Class"] == 0]
                if not legit_part.empty:
                    take = min(legit_needed, len(legit_part), 150)
                    legit_chunks.append(legit_part.sample(n=take, random_state=42))
                    legit_needed -= take

    legit_df = pd.concat(legit_chunks, ignore_index=True) if legit_chunks else pd.DataFrame()
    fraud_df = pd.concat(fraud_chunks, ignore_index=True) if fraud_chunks else pd.DataFrame()
    legit_medians = {
        col: float(legit_df[col].median()) if not legit_df.empty else 0.0
        for col in FEATURE_COLUMNS
    }
    return {
        "legit": legit_df,
        "fraud": fraud_df,
        "legit_medians": legit_medians,
    }


def load_saved_metrics():
    if not METRICS_PATH.exists():
        return None
    return load_metrics(METRICS_PATH)


def classify_with_threshold(features: dict, bundle: dict, threshold: float) -> dict:
    result = predict_transaction(features, bundle)
    prob = result["fraud_probability"]
    if prob is not None:
        flagged = prob >= threshold
        if flagged:
            risk_tier = "HIGH"
        elif prob >= max(0.20, threshold * 0.6):
            risk_tier = "MEDIUM"
        else:
            risk_tier = "LOW"
    else:
        flagged = result["prediction"] == 1
        risk_tier = "HIGH" if flagged else "LOW"
    result["flagged"] = flagged
    result["risk_tier"] = risk_tier
    result["label"] = "Fraudulent" if flagged else "Legitimate"
    return result


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🛡️ Real-Time Intelligent Credit Card Fraud Detection System</div>
            <div class="hero-sub">
                Interactive real-time transaction screening, live visual charts, plain-English risk explanations,
                and persistent database storage powered by Random Forest ML on ULB/Kaggle dataset.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar(metrics) -> tuple[str, float]:
    st.sidebar.title("Navigation & Control")
    page = st.sidebar.radio(
        "Go to",
        ["Live Fraud Monitor", "Instant Check & Batch CSV", "Audit & Stored DB", "Model Performance"],
        label_visibility="collapsed",
    )
    st.sidebar.divider()

    st.sidebar.subheader("Alert Sensitivity")
    threshold = st.sidebar.slider(
        "Fraud probability threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help=(
            "Transactions with fraud probability at or above this percentage are flagged. "
            "Lower values catch more frauds; higher values reduce false alarms."
        ),
    )
    st.sidebar.caption(
        f"Flag transactions with ≥ **{threshold:.0%}** fraud likelihood."
    )

    st.sidebar.divider()
    if metrics:
        test = metrics["test_metrics"]
        st.sidebar.markdown(f"**Active Model:** {metrics['selected_model']}")
        st.sidebar.caption(
            f"Test Precision: {test['precision']:.1%} · "
            f"Recall: {test['recall']:.1%} · "
            f"F1: {test['f1']:.3f}"
        )
    elif MODEL_PATH.exists():
        st.sidebar.markdown("**Active Model:** Loaded from disk")
    else:
        st.sidebar.markdown("**Active Model:** Not trained yet")
    return page, float(threshold)


def _init_stream_state() -> None:
    st.session_state.setdefault("stream_active", True)
    st.session_state.setdefault("stream_rng_counter", 0)


def _append_stream_event(pool: dict, bundle: dict, threshold: float, force_class: int | None = None) -> dict:
    counter = int(st.session_state.get("stream_rng_counter", 0)) + 1
    st.session_state["stream_rng_counter"] = counter
    rng = np.random.default_rng(42 + counter)

    if force_class == 1 and not pool["fraud"].empty:
        row = pool["fraud"].sample(n=1, random_state=int(rng.integers(0, 100_000))).iloc[0]
    elif force_class == 0 and not pool["legit"].empty:
        row = pool["legit"].sample(n=1, random_state=int(rng.integers(0, 100_000))).iloc[0]
    else:
        pick_fraud = (rng.random() < 0.08) and not pool["fraud"].empty
        source = pool["fraud"] if pick_fraud else pool["legit"]
        row = source.sample(n=1, random_state=int(rng.integers(0, 100_000))).iloc[0]

    features = {col: float(row[col]) for col in FEATURE_COLUMNS}
    res = classify_with_threshold(features, bundle, threshold)
    prob = res["fraud_probability"]
    actual_fraud = int(row["Class"]) == 1

    event = {
        "Tx #": counter,
        "Time (UTC)": datetime.now().strftime("%H:%M:%S"),
        "Amount ($)": round(float(row["Amount"]), 2),
        "Risk (%)": round(prob * 100, 1) if prob is not None else (100.0 if res["flagged"] else 0.0),
        "Decision": "🚨 FLAGGED" if res["flagged"] else "✅ APPROVED",
        "Actual Label": "Fraud" if actual_fraud else "Legitimate",
        "Match": "✓" if (res["flagged"] == actual_fraud) else "✗",
        "flagged": bool(res["flagged"]),
        "actual_fraud": actual_fraud,
        "features": features,
    }
    save_stream_event(event)
    return event


def _render_live_stream(pool: dict, bundle: dict, threshold: float, interval_seconds: float) -> None:
    run_every = interval_seconds if st.session_state.get("stream_active", True) else None

    @st.fragment(run_every=run_every)
    def stream_fragment() -> None:
        if st.session_state.get("stream_active", True):
            _append_stream_event(pool, bundle, threshold)

        df_history = load_transaction_history(limit=50)
        if df_history.empty:
            st.info("No stream events yet. Click 'Screen +1 Now' or start the live stream.")
            return

        total = len(df_history)
        flagged_count = int((df_history["is_flagged"] == 1).sum())
        approved_count = total - flagged_count
        alert_rate = (flagged_count / total * 100) if total else 0.0
        latest_row = df_history.iloc[0]

        pill_html = (
            '<span class="stream-pill pill-live">● LIVE STREAMING ACTIVE</span>'
            if st.session_state.get("stream_active", True)
            else '<span class="stream-pill pill-paused">❚❚ STREAM PAUSED</span>'
        )
        st.markdown(
            f"{pill_html} &nbsp; Stored in SQLite database · Showing latest **{total}** screened transactions (threshold ≥ **{threshold:.0%}**).",
            unsafe_allow_html=True,
        )

        kpi = st.columns(5)
        kpi[0].metric("Screened (Total)", f"{total}")
        kpi[1].metric("Approved (Safe)", f"{approved_count}")
        kpi[2].metric("Fraud Alerts", f"{flagged_count}")
        kpi[3].metric("Alert Rate", f"{alert_rate:.1f}%")
        kpi[4].metric("Latest Risk", f"{latest_row['risk_percentage']:.1f}%")

        if latest_row["is_flagged"] == 1:
            st.markdown(
                f"""
                <div class="verdict-card verdict-high">
                    <div class="verdict-heading">🚨 Latest Transaction #{latest_row['tx_number']} Flagged — {latest_row['risk_percentage']:.1f}% Fraud Risk</div>
                    <div class="verdict-detail">
                        Amount: <b>${latest_row['amount']:.2f}</b> · Screened at {latest_row['timestamp']} ·
                        Ground truth: <b>{latest_row['actual_label']}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="verdict-card verdict-low">
                    <div class="verdict-heading">✅ Latest Transaction #{latest_row['tx_number']} Approved — {latest_row['risk_percentage']:.1f}% Fraud Risk</div>
                    <div class="verdict-detail">
                        Amount: <b>${latest_row['amount']:.2f}</b> · Screened at {latest_row['timestamp']} ·
                        Ground truth: <b>{latest_row['actual_label']}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        left_col, right_col = st.columns([1.45, 1.0])
        with left_col:
            display_df = df_history[["tx_number", "timestamp", "amount", "risk_percentage", "decision", "actual_label", "match"]].head(15).rename(
                columns={
                    "tx_number": "Tx #",
                    "timestamp": "Time",
                    "amount": "Amount ($)",
                    "risk_percentage": "Risk (%)",
                    "decision": "Decision",
                    "actual_label": "Actual",
                    "match": "Match"
                }
            )
            st.dataframe(
                display_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Amount ($)": st.column_config.NumberColumn(format="$%.2f"),
                    "Risk (%)": st.column_config.ProgressColumn(
                        "Fraud Risk (%)",
                        min_value=0.0,
                        max_value=100.0,
                        format="%.1f%%",
                    ),
                },
            )

        with right_col:
            chart_data = df_history.head(30).sort_values("tx_number")[["tx_number", "risk_percentage"]].rename(columns={"tx_number": "Tx", "risk_percentage": "Risk (%)"}).set_index("Tx")
            st.caption("Real-Time Risk Score (%) Timeline (Persisted in SQLite)")
            st.area_chart(chart_data, height=280, color="#0B6E4F")

    stream_fragment()


def page_live_monitor(metrics, threshold: float) -> None:
    if not DATA_PATH.exists():
        st.error(DATASET_INSTRUCTIONS)
        return

    init_db()
    stats = class_statistics(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    cards = st.columns(4)
    cards[0].metric(
        "Dataset Transactions",
        f"{stats['total']:,}",
        help="Total historical European cardholder transactions in data/creditcard.csv.",
    )
    cards[1].metric("Legitimate", f"{stats['legitimate']:,}")
    cards[2].metric("Fraudulent", f"{stats['fraud']:,}")
    cards[3].metric(
        "Fraud Rate",
        f"{stats['fraud_percentage']:.3f}%",
        help="Only ~1 in 580 transactions is fraudulent, making precision & recall vital.",
    )

    st.divider()
    st.subheader("Real-Time Streaming Transaction Monitor")
    st.write(
        "Transactions are screened continuously in real time. Results and risk scores update everywhere instantly "
        "and are permanently committed to the SQLite database (`outputs/fraud_system.db`)."
    )

    if not MODEL_PATH.exists():
        st.info("Train the model first by running `python main.py`.")
        return

    _init_stream_state()
    bundle = cached_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    pool = cached_sample_pool(str(DATA_PATH), DATA_PATH.stat().st_mtime)

    c1, c2, c3, c4, c5 = st.columns([1.2, 1.1, 1.3, 1.1, 1.3])
    with c1:
        label = "❚❚ Pause Stream" if st.session_state["stream_active"] else "▶ Start Stream"
        if st.button(label, width="stretch"):
            st.session_state["stream_active"] = not st.session_state["stream_active"]
            st.rerun()
    with c2:
        if st.button("⏭ Screen +1 Now", width="stretch"):
            _append_stream_event(pool, bundle, threshold)
            st.rerun()
    with c3:
        if st.button("🚨 Inject Real Fraud", width="stretch"):
            _append_stream_event(pool, bundle, threshold, force_class=1)
            st.rerun()
    with c4:
        if st.button("🗑 Clear Session Feed", width="stretch"):
            import sqlite3
            from src.database import DB_PATH
            if DB_PATH.exists():
                with sqlite3.connect(str(DB_PATH)) as conn:
                    conn.execute("DELETE FROM transactions")
                    conn.commit()
            st.rerun()
    with c5:
        speed = st.selectbox(
            "Refresh interval",
            options=[1.5, 2.5, 4.0],
            index=1,
            format_func=lambda s: f"Every {s:.1f}s",
            label_visibility="collapsed",
        )

    _render_live_stream(pool, bundle, threshold, speed)

    st.divider()
    st.subheader("Explore Dataset Patterns")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Class Imbalance", "Amount Distribution", "Time Patterns", "Correlations"]
    )
    with tab1:
        show_image(OUTPUT_DIR / "class_distribution.png", "Legitimate vs. Fraudulent Transactions")
    with tab2:
        show_image(OUTPUT_DIR / "amount_distribution.png", "Transaction Amount Distribution by Class")
    with tab3:
        show_image(OUTPUT_DIR / "time_distribution.png", "Transaction Time Density Over 48 Hours")
    with tab4:
        show_image(OUTPUT_DIR / "correlation_matrix.png", "Feature Correlation Heatmap")


def ensure_input_state(medians: dict) -> None:
    for column in FEATURE_COLUMNS:
        st.session_state.setdefault(column, medians.get(column, 0.0))
    st.session_state.setdefault("sample_note", "Baseline legitimate median profile loaded.")


def _load_preset_row(pool: dict, class_value: int | None, note: str, random_pick: bool = False) -> None:
    if class_value == 1:
        subset = pool["fraud"]
    elif class_value == 0:
        subset = pool["legit"]
    else:
        subset = pd.concat([pool["legit"].head(40), pool["fraud"].head(10)], ignore_index=True)

    if subset.empty:
        st.error("No sample transactions found in the dataset.")
        return
    row = subset.sample(n=1).iloc[0] if random_pick else subset.iloc[0]
    for column in FEATURE_COLUMNS:
        st.session_state[column] = float(row[column])
    st.session_state["sample_note"] = note
    st.session_state["sample_true_label"] = int(row["Class"])
    st.rerun()


def _explain_top_signals(values: dict, pool: dict, bundle: dict) -> pd.DataFrame:
    pipeline = bundle["pipeline"]
    model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
    importances = (
        dict(zip(FEATURE_COLUMNS, model.feature_importances_))
        if model is not None and hasattr(model, "feature_importances_")
        else {col: 1.0 / len(FEATURE_COLUMNS) for col in FEATURE_COLUMNS}
    )
    medians = pool["legit_medians"]
    rows = []
    for col in FEATURE_COLUMNS:
        val = float(values[col])
        med = float(medians.get(col, 0.0))
        diff = val - med
        imp = float(importances.get(col, 0.0))
        rows.append(
            {
                "Feature": col,
                "Current Value": round(val, 4),
                "Normal Median": round(med, 4),
                "Shift": round(diff, 4),
                "Model Weight (%)": round(imp * 100, 2),
                "Signal Strength": abs(diff) * imp,
            }
        )
    df = pd.DataFrame(rows).sort_values("Signal Strength", ascending=False).head(6)
    return df.drop(columns=["Signal Strength"])


def page_instant_check(threshold: float) -> None:
    if not MODEL_PATH.exists():
        st.info("Train the model first: `python main.py`")
        return
    if not DATA_PATH.exists():
        st.error(DATASET_INSTRUCTIONS)
        return

    init_db()
    bundle = cached_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    pool = cached_sample_pool(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    ensure_input_state(pool["legit_medians"])

    single_tab, batch_tab = st.tabs(["⚡ Instant Single Interactive Check", "📂 Batch CSV Screener"])

    with single_tab:
        st.write(
            "Adjust the amount, time, or behavior features below — or load a real preset. "
            "The model evaluates and stores results **instantly in real time** as you modify parameters."
        )
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("✅ Normal Purchase", width="stretch"):
                _load_preset_row(pool, 0, "Loaded a real legitimate transaction from data/creditcard.csv.")
        with b2:
            if st.button("🚨 Fraudulent Example", width="stretch"):
                _load_preset_row(pool, 1, "Loaded a real fraudulent transaction from data/creditcard.csv.")
        with b3:
            if st.button("🎲 Random Real Transaction", width="stretch"):
                _load_preset_row(
                    pool,
                    None,
                    "Loaded a random real transaction from the dataset.",
                    random_pick=True,
                )
        with b4:
            if st.button("↺ Reset to Normal", width="stretch"):
                for col in FEATURE_COLUMNS:
                    st.session_state[col] = pool["legit_medians"].get(col, 0.0)
                st.session_state["sample_note"] = "Reset to typical legitimate median values."
                st.session_state.pop("sample_true_label", None)
                st.rerun()

        if st.session_state.get("sample_note"):
            note = st.session_state["sample_note"]
            if "sample_true_label" in st.session_state:
                true_name = "FRAUDULENT" if st.session_state["sample_true_label"] == 1 else "LEGITIMATE"
                note += f" (Original CSV label before edits: **{true_name}** — never passed to the model)"
            st.info(note)

        left_col, right_col = st.columns([1.05, 1.15])
        with left_col:
            st.markdown("#### Transaction Parameters")
            st.number_input(
                "Transaction Amount ($)",
                min_value=0.0,
                max_value=50_000.0,
                step=5.0,
                format="%.2f",
                key="Amount",
                help="Purchase value in currency units.",
            )
            st.number_input(
                "Time (seconds since start of 48h log)",
                min_value=0.0,
                max_value=200_000.0,
                step=60.0,
                format="%.0f",
                key="Time",
                help="Elapsed seconds since the first transaction in the two-day dataset.",
            )
            with st.expander("Advanced: Anonymized Behavioral PCA Features (V1–V28)", expanded=False):
                grid = st.columns(4)
                v_columns = [col for col in FEATURE_COLUMNS if col.startswith("V")]
                for index, col in enumerate(v_columns):
                    with grid[index % 4]:
                        st.number_input(col, key=col, step=0.25, format="%.4f")

        values = {col: float(st.session_state[col]) for col in FEATURE_COLUMNS}
        result = classify_with_threshold(values, bundle, threshold)
        prob = result["fraud_probability"]

        # Persist instant check to DB automatically on evaluation
        try:
            save_instant_check(
                amount=float(values["Amount"]),
                time_feat=float(values["Time"]),
                risk_pct=round(prob * 100, 2) if prob is not None else 0.0,
                risk_tier=result["risk_tier"],
                features=values
            )
        except Exception:
            pass

        with right_col:
            st.markdown("#### Real-Time Risk Assessment")
            if result["risk_tier"] == "HIGH":
                st.markdown(
                    f"""
                    <div class="verdict-card verdict-high">
                        <div class="verdict-heading">🚨 HIGH RISK — POTENTIAL FRAUD</div>
                        <div class="verdict-detail">
                            Fraud likelihood is <b>{prob:.1%}</b> (above your <b>{threshold:.0%}</b> alert threshold).
                            Recommended action: <b>Hold & Verify Cardholder</b>.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif result["risk_tier"] == "MEDIUM":
                st.markdown(
                    f"""
                    <div class="verdict-card verdict-mid">
                        <div class="verdict-heading">⚠️ ELEVATED RISK — MONITOR</div>
                        <div class="verdict-detail">
                            Fraud likelihood is <b>{prob:.1%}</b> (below your <b>{threshold:.0%}</b> block cutoff,
                            but elevated above baseline).
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                prob_text = "n/a" if prob is None else f"{prob:.1%}"
                st.markdown(
                    f"""
                    <div class="verdict-card verdict-low">
                        <div class="verdict-heading">✅ LOW RISK — LEGITIMATE</div>
                        <div class="verdict-detail">
                            Fraud likelihood is <b>{prob_text}</b> (safely below your <b>{threshold:.0%}</b> alert threshold).
                            Recommended action: <b>Approve</b>.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if prob is not None:
                st.progress(min(max(prob, 0.0), 1.0), text=f"Estimated Fraud Probability: {prob:.2%}")

            st.markdown("**Key Signals Driving This Assessment**")
            st.dataframe(
                _explain_top_signals(values, pool, bundle),
                width="stretch",
                hide_index=True,
            )

    with batch_tab:
        st.write(
            "Upload any transaction CSV containing `Time`, `V1`–`V28`, and `Amount` to screen all rows in real time."
        )
        sample_csv_df = pd.concat(
            [
                pool["legit"].head(20)[FEATURE_COLUMNS],
                pool["fraud"].head(5)[FEATURE_COLUMNS],
            ],
            ignore_index=True,
        ).sample(frac=1.0, random_state=42)
        st.download_button(
            "⬇ Download Sample 25-Transaction CSV to Test",
            data=sample_csv_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_transactions.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Choose a transaction CSV file", type=["csv"])
        if uploaded is not None:
            try:
                raw_df = pd.read_csv(uploaded)
                scored = predict_batch(raw_df, bundle)
                if has_probability(bundle["pipeline"]):
                    scored["predicted_class"] = (scored["fraud_probability"] >= threshold).astype(int)
                    scored["predicted_label"] = np.where(
                        scored["predicted_class"] == 1, "Fraudulent", "Legitimate"
                    )
                scored["Risk (%)"] = (scored["fraud_probability"] * 100).round(2)

                total_rows = len(scored)
                fraud_rows = int((scored["predicted_class"] == 1).sum())
                legit_rows = total_rows - fraud_rows

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Rows Screened", f"{total_rows:,}")
                m2.metric("Approved", f"{legit_rows:,}")
                m3.metric("Flagged Frauds", f"{fraud_rows:,}")
                m4.metric("Flagged Rate", f"{(fraud_rows / total_rows * 100) if total_rows else 0:.2f}%")

                only_flagged = st.checkbox("Show flagged frauds only", value=fraud_rows > 0)
                view_df = scored.loc[scored["predicted_class"] == 1] if only_flagged else scored
                st.dataframe(
                    view_df.head(200),
                    width="stretch",
                    column_config={
                        "Risk (%)": st.column_config.ProgressColumn(
                            "Fraud Risk (%)",
                            min_value=0.0,
                            max_value=100.0,
                            format="%.1f%%",
                        )
                    },
                )
                st.download_button(
                    "⬇ Download Scored Predictions CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="scored_transactions.csv",
                    mime="text/csv",
                )
            except Exception as error:
                st.error(f"Could not score uploaded CSV: {error}")


def page_audit_db() -> None:
    st.subheader("Database Audit & Persistent Transaction Logs")
    st.write(
        "All real-time stream screening events and interactive checks are securely and permanently stored "
        "in the local SQLite database (`outputs/fraud_system.db`). View history, export logs, or inspect records."
    )

    init_db()
    stream_df = load_transaction_history(limit=200)
    instant_df = load_instant_history(limit=100)

    tab1, tab2 = st.tabs(["📊 Live Stream Event History", "⚡ Instant Check History"])

    with tab1:
        st.markdown(f"**Total Stored Stream Events:** {len(stream_df):,}")
        if not stream_df.empty:
            st.dataframe(
                stream_df[["tx_number", "timestamp", "amount", "risk_percentage", "decision", "actual_label", "match"]].rename(
                    columns={
                        "tx_number": "Tx #",
                        "timestamp": "Time",
                        "amount": "Amount ($)",
                        "risk_percentage": "Risk (%)",
                        "decision": "Decision",
                        "actual_label": "Actual",
                        "match": "Match"
                    }
                ),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "⬇ Export All Stream History to CSV",
                data=stream_df.to_csv(index=False).encode("utf-8"),
                file_name="stream_audit_log.csv",
                mime="text/csv",
            )
        else:
            st.info("No stream events stored in database yet. Visit the 'Live Fraud Monitor' tab.")

    with tab2:
        st.markdown(f"**Total Stored Instant Checks:** {len(instant_df):,}")
        if not instant_df.empty:
            st.dataframe(
                instant_df[["id", "timestamp", "amount", "time_feature", "risk_percentage", "risk_tier"]].rename(
                    columns={
                        "id": "Check ID",
                        "timestamp": "Timestamp",
                        "amount": "Amount ($)",
                        "time_feature": "Time Feature",
                        "risk_percentage": "Risk (%)",
                        "risk_tier": "Risk Tier"
                    }
                ),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "⬇ Export Instant Check History to CSV",
                data=instant_df.to_csv(index=False).encode("utf-8"),
                file_name="instant_check_audit_log.csv",
                mime="text/csv",
            )
        else:
            st.info("No instant checks stored yet. Visit the 'Instant Check & Batch CSV' tab.")


def comparison_table(rows: list) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    columns = ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    frame = frame.loc[:, [column for column in columns if column in frame.columns]]
    frame = frame.rename(
        columns={
            "model": "Model",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1-score",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
        }
    )
    number_columns = [column for column in frame.columns if column != "Model"]
    return frame.style.format({column: "{:.4f}" for column in number_columns})


def page_performance(metrics) -> None:
    st.subheader("Model Performance & Evaluation")
    if not metrics:
        st.info("No metrics yet. From the project folder, run: `python main.py`")
        return

    test = metrics["test_metrics"]
    st.success(
        f"**Selected Model: {metrics['selected_model']}** — On the held-out test set of "
        f"**{test['true_negative'] + test['false_positive'] + test['false_negative'] + test['true_positive']:,}** "
        f"transactions, it caught **{test['true_positive']} of {test['true_positive'] + test['false_negative']}** real frauds "
        f"({test['recall']:.1%} recall) with only **{test['false_positive']}** false alarms "
        f"({test['precision']:.1%} precision)."
    )

    values = st.columns(6)
    labels = [
        ("Accuracy", "accuracy", "Share of all predictions correct (misleading on rare-fraud data)."),
        ("Precision", "precision", "When the model raises an alert, how often it is truly fraud."),
        ("Recall", "recall", "Share of real frauds caught by the model."),
        ("F1-score", "f1", "Balanced harmonic mean of Precision and Recall (selection metric)."),
        ("ROC-AUC", "roc_auc", "Ranking quality across thresholds."),
        ("PR-AUC", "pr_auc", "Precision-Recall area; most informative under severe imbalance."),
    ]
    for column, (label, key, help_text) in zip(values, labels):
        number = test.get(key)
        column.metric(label, "n/a" if number is None else f"{number:.4f}", help=help_text)

    tab_test, tab_models, tab_imb, tab_tune = st.tabs(
        ["Held-Out Test Results", "5-Model Comparison", "Imbalance Strategies", "Tuning Details"]
    )

    with tab_test:
        left, right = st.columns(2)
        with left:
            show_image(OUTPUT_DIR / "confusion_matrix.png", "Test-set Confusion Matrix")
            st.caption(
                f"True negatives: {test['true_negative']:,} | "
                f"False alarms: {test['false_positive']:,} | "
                f"Missed frauds: {test['false_negative']:,} | "
                f"Caught frauds: {test['true_positive']:,}"
            )
        with right:
            show_image(OUTPUT_DIR / "roc_curve.png", "Test ROC Curve")
        show_image(OUTPUT_DIR / "pr_curve.png", "Test Precision-Recall Curve")
        st.code(test["classification_report"])

    with tab_models:
        st.write(metrics["accuracy_explanation"])
        st.caption(metrics["selection_rule"])
        st.dataframe(comparison_table(metrics["validation_comparison"]), width="stretch")
        show_image(OUTPUT_DIR / "model_comparison.png", "Validation Metric Comparison")

    with tab_imb:
        st.write(metrics["imbalance_explanation"])
        st.dataframe(comparison_table(metrics["imbalance_comparison"]), width="stretch")
        show_image(OUTPUT_DIR / "imbalance_comparison.png", "Imbalance Strategies (Logistic Regression)")

    with tab_tune:
        tuning = metrics["tuning"]
        st.write(f"**Method:** {tuning['method']} optimizing `{tuning['scoring']}`")
        st.write(f"**Cross-validation:** {tuning['cv']}")
        st.write(f"**Best cross-validated F1:** {tuning['best_cv_f1']:.4f}")
        st.json(tuning["best_params"])
        st.write("**Parameter descriptions:**")
        for name, note in tuning["parameter_notes"].items():
            st.write(f"- **{name}:** {note}")
        st.caption(f"Imbalance strategy in saved pipeline: {metrics['imbalance_strategy']}")


def main() -> None:
    metrics = load_saved_metrics()
    page, threshold = sidebar(metrics)
    render_hero()
    if page == "Live Fraud Monitor":
        page_live_monitor(metrics, threshold)
    elif page == "Instant Check & Batch CSV":
        page_instant_check(threshold)
    elif page == "Audit & Stored DB":
        page_audit_db()
    else:
        page_performance(metrics)


main()
