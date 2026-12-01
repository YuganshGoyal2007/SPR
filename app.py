"""Student Performance Prediction & Scientific Computing Dashboard."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import cProfile
import io
import json
import pstats
import time

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from sklearn.metrics import f1_score
import streamlit as st

from src.data_utils import (
    FEATURES,
    TARGET_CLF,
    TARGET_REG,
    clean_dataset,
    load_dataset,
    make_sample_data,
)
from src.modeling import predict_one, train_models
from src.scientific_methods import (
    basic_calculations,
    fit_and_optimize_demo,
    interpolation_ode_demo,
    linear_algebra_demo,
    matrix_demo,
    multiprocessing_square_sum,
    numpy_demo,
    profile_demo,
    root_and_integral_demo,
)


st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)


FEATURE_LABELS = {
    "attendance_pct": "Attendance",
    "study_hours_per_day": "Study Hours",
    "assignment_avg": "Assignments",
    "previous_marks": "Previous Marks",
    "sleep_hours": "Sleep Hours",
    "class_participation": "Participation",
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #f5f6fc 0%, #eef0fb 55%, #f8f9fe 100%);
        }
        .block-container {
            padding-top: 3.2rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        .hero-badge {
            display: inline-block;
            background: linear-gradient(90deg, #5b54f0 0%, #8b5cf6 100%);
            color: #ffffff;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            text-transform: uppercase;
            margin-bottom: 0.65rem;
            box-shadow: 0 4px 12px rgba(91, 84, 240, 0.25);
        }
        .hero-title {
            font-size: 2.35rem;
            font-weight: 800;
            line-height: 1.15;
            color: #0f172a;
            margin: 0;
        }
        .hero-title span {
            background: linear-gradient(90deg, #5b54f0 0%, #7c3aed 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            color: #475569;
            margin-top: 0.45rem;
            margin-bottom: 0.9rem;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e6e9f5;
            border-radius: 16px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 8px 24px rgba(79, 70, 229, 0.06);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748b;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.85rem;
            font-weight: 800;
            color: #111827;
            line-height: 1.15;
        }
        .kpi-value-accent {
            color: #5b54f0;
        }
        .kpi-sub-green {
            font-size: 0.78rem;
            font-weight: 600;
            color: #10b981;
            margin-top: 0.25rem;
        }
        .kpi-sub-muted {
            font-size: 0.78rem;
            color: #64748b;
            margin-top: 0.25rem;
        }
        .surface-card {
            background: #ffffff;
            border: 1px solid #e6e9f5;
            border-radius: 18px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 10px 28px rgba(79, 70, 229, 0.06);
            margin-bottom: 1rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border: 1px solid #e6e9f5 !important;
            border-radius: 18px !important;
            box-shadow: 0 10px 28px rgba(79, 70, 229, 0.06);
            padding: 1rem 1.15rem;
        }
        .card-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.25rem;
        }
        .card-caption {
            font-size: 0.8rem;
            color: #64748b;
            margin-bottom: 0.65rem;
        }
        .result-card-pass {
            background: linear-gradient(135deg, #ecfdf5 0%, #f0fdf4 100%);
            border: 1px solid #a7f3d0;
            border-radius: 16px;
            padding: 1.15rem;
            text-align: center;
            margin-top: 0.75rem;
        }
        .result-card-support {
            background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
            border: 1px solid #fde68a;
            border-radius: 16px;
            padding: 1.15rem;
            text-align: center;
            margin-top: 0.75rem;
        }
        .result-badge-pass {
            font-size: 1.75rem;
            font-weight: 800;
            color: #059669;
            letter-spacing: 0.04em;
        }
        .result-badge-support {
            font-size: 1.45rem;
            font-weight: 800;
            color: #d97706;
            letter-spacing: 0.03em;
        }
        .result-meta {
            font-size: 0.88rem;
            font-weight: 600;
            color: #334155;
            margin-top: 0.35rem;
        }
        .pipeline-card {
            background: #ffffff;
            border: 1px solid #e6e9f5;
            border-radius: 16px;
            padding: 1rem 1.25rem;
            box-shadow: 0 6px 20px rgba(79, 70, 229, 0.05);
        }
        .pipeline-steps {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-top: 0.6rem;
        }
        .pipeline-step {
            background: #f8f9ff;
            border: 1px solid #e0e4fa;
            border-radius: 12px;
            padding: 0.55rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: #1e293b;
            text-align: center;
            flex: 1 1 115px;
        }
        .pipeline-step span {
            display: block;
            color: #5b54f0;
            font-size: 0.7rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .impact-card {
            background: linear-gradient(135deg, #5b54f0 0%, #7c3aed 100%);
            border-radius: 16px;
            padding: 1.2rem 1.35rem;
            color: #ffffff;
            box-shadow: 0 10px 26px rgba(91, 84, 240, 0.25);
            height: 100%;
        }
        .impact-title {
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            opacity: 0.92;
            margin-bottom: 0.45rem;
        }
        .impact-body {
            font-size: 0.88rem;
            line-height: 1.5;
            opacity: 0.96;
        }
        .api-box {
            background: #16182c;
            color: #e2e8f0;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.84rem;
            line-height: 1.5;
            border: 1px solid #2e325c;
        }
        .tech-pill {
            display: inline-block;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 999px;
            padding: 0.3rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: #334155;
            margin-right: 0.4rem;
            margin-bottom: 0.35rem;
        }
        .mini-metrics {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.5rem;
            margin-top: 0.35rem;
            padding-top: 0.65rem;
            border-top: 1px solid #f1f5f9;
            text-align: center;
        }
        .mini-metric-label {
            font-size: 0.74rem;
            font-weight: 600;
            color: #64748b;
        }
        .mini-metric-val {
            font-size: 1.1rem;
            font-weight: 800;
            color: #0f172a;
            margin-top: 0.1rem;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #5b54f0 0%, #7c3aed 100%);
            border: none;
            border-radius: 10px;
            font-weight: 700;
            color: #ffffff;
            box-shadow: 0 4px 14px rgba(91, 84, 240, 0.28);
        }
        div.stButton > button[kind="primary"]:hover {
            opacity: 0.94;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: #ffffff;
            padding: 0.4rem;
            border-radius: 14px;
            border: 1px solid #e6e9f5;
            box-shadow: 0 4px 14px rgba(79, 70, 229, 0.04);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 0.45rem 1rem;
            font-weight: 600;
            color: #475569;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, #5b54f0 0%, #7c3aed 100%) !important;
            color: #ffffff !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def get_default_data() -> pd.DataFrame:
    return load_dataset()


@st.cache_resource
def get_trained_models(df_clean: pd.DataFrame, test_size: float, seed: int, model_name: str):
    return train_models(df_clean, test_size=test_size, random_state=seed, model_name=model_name)


def compute_feature_importance(clf_model) -> pd.DataFrame:
    """Extract normalized feature importances from the trained classification pipeline."""
    estimator = clf_model[-1]
    if hasattr(estimator, "feature_importances_"):
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw = np.abs(np.asarray(estimator.coef_[0], dtype=float))
    else:
        raw = np.ones(len(FEATURES), dtype=float)

    max_val = float(raw.max()) if raw.size and raw.max() > 0 else 1.0
    norm = raw / max_val
    df_imp = pd.DataFrame({
        "Feature": [FEATURE_LABELS.get(f, f) for f in FEATURES],
        "Importance": norm,
    }).sort_values("Importance", ascending=True)
    return df_imp


def make_donut_chart(accuracy: float, precision: float, recall: float, f1: float) -> go.Figure:
    """Create the donut chart matching the Model Performance card."""
    acc_pct = round(accuracy * 100)
    labels = [
        f"Accuracy  {accuracy*100:.0f}%",
        f"Precision  {precision*100:.0f}%",
        f"Recall  {recall*100:.0f}%",
        f"F1-Score  {f1*100:.0f}%",
    ]
    values = [max(accuracy, 0.01), max(precision, 0.01), max(recall, 0.01), max(f1, 0.01)]
    colors = ["#6d5dfc", "#14b8a6", "#f59e0b", "#8b5cf6"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.68,
                marker=dict(colors=colors, line=dict(color="#ffffff", width=3)),
                textinfo="none",
                hovertemplate="%{label}<extra></extra>",
                sort=False,
            )
        ]
    )
    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            xanchor="left",
            x=1.02,
            font=dict(size=12, color="#334155"),
        ),
        margin=dict(t=8, b=8, l=4, r=4),
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        annotations=[
            dict(
                text=f"<b>{acc_pct}%</b><br><span style='font-size:11px;color:#64748b'>Accuracy</span>",
                x=0.5,
                y=0.5,
                font=dict(size=20, color="#111827"),
                showarrow=False,
                align="center",
            )
        ],
    )
    return fig


def make_importance_chart(df_imp: pd.DataFrame) -> go.Figure:
    """Create the horizontal color-coded Feature Importance chart."""
    palette = ["#818cf8", "#6366f1", "#ec4899", "#f59e0b", "#14b8a6", "#7c3aed"]
    colors = palette[-len(df_imp):]
    fig = go.Figure(
        go.Bar(
            x=df_imp["Importance"],
            y=df_imp["Feature"],
            orientation="h",
            marker=dict(color=colors, cornerradius=6),
            hovertemplate="%{y}: %{x:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis=dict(title="Importance", range=[0, 1.08], gridcolor="#f1f5f9", zeroline=False, tickfont=dict(size=11)),
        yaxis=dict(title="", automargin=True, tickfont=dict(size=12, color="#334155")),
        margin=dict(t=8, b=36, l=8, r=16),
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_main_dashboard_tab(
    clean_df: pd.DataFrame,
    reg_model,
    clf_model,
    metrics: dict,
    model_name: str,
) -> None:
    acc = metrics["accuracy"]
    prec = metrics["precision"]
    rec = metrics["recall"]
    f1 = float(f1_score(metrics["y_test_clf"], metrics["pred_clf"], pos_label="Pass", zero_division=0))
    perf_tag = "High Performance" if acc >= 0.80 else "Moderate Fit"

    left_col, right_col = st.columns([2.05, 1.05], gap="large")

    with left_col:
        # Top 3 KPI cards
        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Model Accuracy</div>
                    <div class="kpi-value">{acc * 100:.0f}%</div>
                    <div class="kpi-sub-green">{perf_tag}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Model Type</div>
                    <div class="kpi-value" style="font-size:1.35rem;">{model_name}</div>
                    <div class="kpi-sub-muted">Pass / Needs Support + Marks</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Dataset Size</div>
                    <div class="kpi-value kpi-value-accent">{len(clean_df)}</div>
                    <div class="kpi-sub-muted">Cleaned Student Records</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

        # Two visualization cards: Model Performance + Feature Importance
        c_perf, c_imp = st.columns(2, gap="medium")
        with c_perf:
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="card-title">Model Performance</div>
                    <div class="card-caption">Evaluated on holdout test split</div>
                    """,
                    unsafe_allow_html=True,
                )
                st.plotly_chart(make_donut_chart(acc, prec, rec, f1), use_container_width=True)
                st.markdown(
                    f"""
                    <div class="mini-metrics">
                        <div><div class="mini-metric-label">Precision</div><div class="mini-metric-val">{prec*100:.0f}%</div></div>
                        <div><div class="mini-metric-label">Recall</div><div class="mini-metric-val">{rec*100:.0f}%</div></div>
                        <div><div class="mini-metric-label">F1-Score</div><div class="mini-metric-val">{f1*100:.0f}%</div></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with c_imp:
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="card-title">Feature Importance</div>
                    <div class="card-caption">Relative contribution to pass prediction</div>
                    """,
                    unsafe_allow_html=True,
                )
                df_imp = compute_feature_importance(clf_model)
                st.plotly_chart(make_importance_chart(df_imp), use_container_width=True)
                st.markdown(
                    f"""
                    <div class="mini-metrics">
                        <div><div class="mini-metric-label">MAE</div><div class="mini-metric-val">{metrics['mae']:.2f}</div></div>
                        <div><div class="mini-metric-label">RMSE</div><div class="mini-metric-val">{metrics['rmse']:.2f}</div></div>
                        <div><div class="mini-metric-label">R²</div><div class="mini-metric-val">{metrics['r2']:.2f}</div></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with right_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">🤖 Predict Outcome</div>
                <div class="card-caption">Enter student details for instant prediction</div>
                """,
                unsafe_allow_html=True,
            )
            with st.form("predict_outcome_form"):
                i1, i2 = st.columns(2)
                attendance = i1.number_input("Attendance (%)", min_value=35.0, max_value=100.0, value=92.0, step=1.0)
                study_hours = i2.number_input("Study Hrs/Day", min_value=0.2, max_value=9.0, value=5.5, step=0.2)
                i3, i4 = st.columns(2)
                previous_marks = i3.number_input("Previous (%)", min_value=10.0, max_value=100.0, value=84.0, step=1.0)
                assignment_avg = i4.number_input("Assignments (%)", min_value=15.0, max_value=100.0, value=88.0, step=1.0)
                i5, i6 = st.columns(2)
                sleep_hours = i5.number_input("Sleep Hrs/Day", min_value=3.0, max_value=10.0, value=7.5, step=0.5)
                participation = i6.number_input("Participation (1–5)", min_value=1.0, max_value=5.0, value=4.2, step=0.2)
                submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

            sample = {
                "attendance_pct": float(attendance),
                "study_hours_per_day": float(study_hours),
                "assignment_avg": float(assignment_avg),
                "previous_marks": float(previous_marks),
                "sleep_hours": float(sleep_hours),
                "class_participation": float(participation),
            }
            pred_marks, pred_status = predict_one(reg_model, clf_model, sample)
            row_df = pd.DataFrame([sample])
            if hasattr(clf_model, "predict_proba"):
                probs = clf_model.predict_proba(row_df)[0]
                classes = list(clf_model.classes_)
                conf = float(probs[classes.index(pred_status)]) * 100.0
            else:
                conf = 90.0

            st.session_state["last_prediction_payload"] = {
                "prediction": pred_status,
                "estimated_marks": round(pred_marks, 1),
                "confidence": round(conf, 1),
            }

            if pred_status == "Pass":
                st.markdown(
                    f"""
                    <div class="result-card-pass">
                        <div style="font-size:0.78rem;font-weight:600;color:#475569;">Prediction Result</div>
                        <div class="result-badge-pass">PASS ✓</div>
                        <div class="result-meta">Confidence: {conf:.1f}% &nbsp;•&nbsp; Est. Marks: {pred_marks:.1f} / 100</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-card-support">
                        <div style="font-size:0.78rem;font-weight:600;color:#475569;">Prediction Result</div>
                        <div class="result-badge-support">NEEDS SUPPORT</div>
                        <div class="result-meta">Confidence: {conf:.1f}% &nbsp;•&nbsp; Est. Marks: {pred_marks:.1f} / 100</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if submitted:
                st.toast(f"Predicted {pred_status} ({pred_marks:.1f} marks)")

    # Bottom Pipeline + Impact Strip (matching bottom of showcase)
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    p_col, i_col = st.columns([2.05, 1.05], gap="large")
    with p_col:
        st.markdown(
            """
            <div class="pipeline-card">
                <div style="font-size:0.82rem;font-weight:700;letter-spacing:0.06em;color:#5b54f0;text-transform:uppercase;">
                    Project Pipeline
                </div>
                <div class="pipeline-steps">
                    <div class="pipeline-step"><span>01</span>Data Collection</div>
                    <div class="pipeline-step"><span>02</span>Preprocessing</div>
                    <div class="pipeline-step"><span>03</span>Feature Analysis</div>
                    <div class="pipeline-step"><span>04</span>Model Training</div>
                    <div class="pipeline-step"><span>05</span>Evaluation</div>
                    <div class="pipeline-step"><span>06</span>Live Prediction</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i_col:
        st.markdown(
            """
            <div class="impact-card">
                <div class="impact-title">🎯 Educational Demo Impact</div>
                <div class="impact-body">
                    Illustrates how academic indicators relate to estimated outcomes using synthetic data.
                    Estimates only — never use to label, rank, or deny opportunities to real students.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_eda_tab(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    st.subheader("Dataset Cleaning & Exploratory Data Analysis")
    missing_raw = int(raw_df.isna().sum().sum())
    dup_raw = int(raw_df.duplicated().sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Rows", len(raw_df))
    c2.metric("Cleaned Rows", len(clean_df), delta=f"-{dup_raw} duplicate" if dup_raw else "0 duplicates")
    c3.metric("Missing Cells (Raw)", missing_raw)
    c4.metric("Missing Cells (Cleaned)", int(clean_df.isna().sum().sum()))

    col1, col2 = st.columns(2)
    with col1:
        fig_hist = px.histogram(
            clean_df,
            x=TARGET_REG,
            color=TARGET_CLF,
            nbins=24,
            marginal="box",
            title="Final Marks Distribution by Pass Status",
            color_discrete_map={"Pass": "#10b981", "Needs Support": "#f59e0b"},
        )
        fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        corr = clean_df[FEATURES + [TARGET_REG]].corr()
        fig_corr, ax = plt.subplots(figsize=(6.4, 4.4))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="Purples", ax=ax)
        ax.set_title("Feature Correlation Matrix")
        fig_corr.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        selected_feat = st.selectbox("Inspect Feature vs. Final Marks", FEATURES, index=1)
        fig_scatter = px.scatter(
            clean_df,
            x=selected_feat,
            y=TARGET_REG,
            color=TARGET_CLF,
            opacity=0.78,
            title=f"{FEATURE_LABELS.get(selected_feat, selected_feat)} vs. Final Marks",
            color_discrete_map={"Pass": "#10b981", "Needs Support": "#f59e0b"},
        )
        fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff")
        st.plotly_chart(fig_scatter, use_container_width=True)
    with c_right:
        st.markdown("**Cleaned Dataset Preview**")
        st.dataframe(clean_df.head(15), use_container_width=True, height=360)


def render_evaluation_tab(metrics: dict) -> None:
    st.subheader("Model Diagnostics & Prediction Payload")
    p_left, p_right = st.columns(2, gap="large")

    with p_left:
        eval_df = pd.DataFrame({
            "Actual Marks": metrics["y_test_reg"],
            "Predicted Marks": metrics["pred_reg"],
        })
        fig_reg = px.scatter(
            eval_df,
            x="Actual Marks",
            y="Predicted Marks",
            title="Regression: Actual vs. Predicted Final Marks",
            opacity=0.75,
            color_discrete_sequence=["#5b54f0"],
        )
        min_v = float(min(eval_df["Actual Marks"].min(), eval_df["Predicted Marks"].min()))
        max_v = float(max(eval_df["Actual Marks"].max(), eval_df["Predicted Marks"].max()))
        fig_reg.add_trace(
            go.Scatter(x=[min_v, max_v], y=[min_v, max_v], mode="lines", name="Ideal y = x", line=dict(dash="dash", color="#10b981"))
        )
        fig_reg.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff")
        st.plotly_chart(fig_reg, use_container_width=True)

    with p_right:
        cm = metrics["confusion_matrix"]
        labels = metrics["labels"]
        fig_cm, ax = plt.subplots(figsize=(5.5, 4.2))
        sns.heatmap(cm, annot=True, fmt="d", cmap="BuPu", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title("Classification Confusion Matrix")
        fig_cm.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    payload = st.session_state.get(
        "last_prediction_payload",
        {"prediction": "Pass", "estimated_marks": 72.4, "confidence": 93.4},
    )
    payload_str = json.dumps(payload, indent=2)
    st.markdown("**Latest Prediction JSON Output**")
    st.markdown(f"<div class='api-box'>POST /predict<br><pre style='margin:0.4rem 0 0 0;color:#a5f3fc;'>{payload_str}</pre></div>", unsafe_allow_html=True)


def render_scientific_tab(clean_df: pd.DataFrame) -> None:
    st.subheader("Scientific Computing Lab Demonstrations")
    tab_calc, tab_scipy, tab_net, tab_perf = st.tabs([
        "1. Basics, NumPy & Linear Algebra",
        "2. SciPy Calculus, ODE & Optimization",
        "3. NetworkX Support Network",
        "4. Profiling & Multiprocessing",
    ])

    with tab_calc:
        c1, c2 = st.columns(2)
        a_val = c1.number_input("Value a", value=12, step=1)
        b_val = c2.number_input("Value b", value=5, min_value=1, step=1)
        st.json(basic_calculations(a_val, b_val))

        col_np, col_mat, col_la = st.columns(3)
        with col_np:
            st.markdown("**NumPy Vector Operations**")
            st.json({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in numpy_demo().items()})
        with col_mat:
            st.markdown("**Matrix Operations**")
            st.json({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in matrix_demo().items()})
        with col_la:
            st.markdown("**Linear Algebra (Ax = b, Eigen)**")
            st.json({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in linear_algebra_demo().items()})

    with tab_scipy:
        r_res = root_and_integral_demo()
        i_res = interpolation_ode_demo()
        o_res = fit_and_optimize_demo()

        s1, s2, s3 = st.columns(3)
        s1.metric("Root of x² - 9 = 0", f"{r_res['root_of_x2_minus_9']:.4f}")
        s2.metric("Integral ∫₀³ x² dx", f"{r_res['integral_x2_0_to_3']:.4f}")
        s3.metric("Interpolated y(1.5)", f"{i_res['interpolated_at_1_5']:.2f}")

        g1, g2 = st.columns(2)
        with g1:
            fig_ode = px.line(
                x=i_res["ode_t"],
                y=i_res["ode_y"],
                markers=True,
                labels={"x": "t", "y": "y(t)"},
                title="SciPy solve_ivp: dy/dt = 2t, y(0) = 0",
                color_discrete_sequence=["#5b54f0"],
            )
            st.plotly_chart(fig_ode, use_container_width=True)
        with g2:
            z_grid = np.linspace(-1, 7, 100)
            fig_opt = px.line(
                x=z_grid,
                y=(z_grid - 3) ** 2 + 2,
                labels={"x": "z", "y": "(z - 3)² + 2"},
                title=f"SciPy minimize: min at x={o_res['minimum_x']:.2f}, f={o_res['minimum_value']:.2f}",
                color_discrete_sequence=["#14b8a6"],
            )
            fig_opt.add_trace(
                go.Scatter(x=[o_res["minimum_x"]], y=[o_res["minimum_value"]], mode="markers", marker=dict(size=11, color="#ec4899"), name="Minimum")
            )
            st.plotly_chart(fig_opt, use_container_width=True)

    with tab_net:
        cohort_size = st.slider("Sample cohort size", 10, 30, 16)
        sample_df = clean_df.head(cohort_size).copy()

        G = nx.Graph()
        for _, row in sample_df.iterrows():
            G.add_node(row["student_id"], status=row[TARGET_CLF])

        mentors = sample_df[sample_df[TARGET_CLF] == "Pass"]["student_id"].tolist()
        learners = sample_df[sample_df[TARGET_CLF] == "Needs Support"]["student_id"].tolist()
        for idx, learner in enumerate(learners):
            if mentors:
                G.add_edge(learner, mentors[idx % len(mentors)])
        for idx in range(0, len(mentors) - 1, 2):
            G.add_edge(mentors[idx], mentors[idx + 1])

        pos = nx.spring_layout(G, seed=42)
        node_colors = ["#10b981" if G.nodes[n]["status"] == "Pass" else "#f59e0b" for n in G.nodes]
        fig_net, ax = plt.subplots(figsize=(7.5, 4.4))
        nx.draw_networkx(G, pos=pos, ax=ax, node_color=node_colors, node_size=550, font_size=8, font_color="white", edge_color="#cbd5e1")
        ax.set_title("Peer-Support Network (Green: Pass, Amber: Needs Support)")
        ax.axis("off")
        fig_net.tight_layout()
        st.pyplot(fig_net)
        plt.close(fig_net)

    with tab_perf:
        n_items = st.slider("Vector size (n)", 50_000, 500_000, 200_000, step=50_000)
        if st.button("Run Vectorization Benchmark"):
            res = profile_demo(n=n_items)
            b1, b2, b3 = st.columns(3)
            b1.metric("Python List Time", f"{res['list_seconds']*1000:.2f} ms")
            b2.metric("NumPy Array Time", f"{res['numpy_seconds']*1000:.2f} ms")
            b3.metric("NumPy Speedup", f"{res['list_seconds'] / max(res['numpy_seconds'], 1e-9):.1f}x")

            pr = cProfile.Profile()
            pr.enable()
            multiprocessing_square_sum(range(50_000))
            pr.disable()
            buf = io.StringIO()
            pstats.Stats(pr, stream=buf).sort_stats("tottime").print_stats(6)
            st.code(buf.getvalue(), language="text")

        if st.button("Run Parallel Chunk Sum"):
            chunks = [range(i * 25_000, (i + 1) * 25_000) for i in range(4)]
            t0 = time.perf_counter()
            try:
                with ProcessPoolExecutor(max_workers=2) as pool:
                    totals = list(pool.map(multiprocessing_square_sum, chunks))
                mode = "ProcessPoolExecutor"
            except Exception:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    totals = list(pool.map(multiprocessing_square_sum, chunks))
                mode = "ThreadPoolExecutor (fallback)"
            st.info(f"Completed via **{mode}** in `{time.perf_counter() - t0:.3f}s`. Total square sum = `{sum(totals):,}`")


def main() -> None:
    inject_custom_css()

    with st.sidebar:
        st.header("Model & Data Controls")
        uploaded = st.file_uploader("Upload Custom CSV", type=["csv"])
        model_name = st.selectbox("Model Family", ["Random Forest", "Linear"], index=0)
        test_size = st.slider("Test Split Ratio", 0.10, 0.40, 0.20, 0.05)
        seed = int(st.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1))

        if st.button("Regenerate Synthetic Preview"):
            st.session_state["synthetic_override"] = make_sample_data(n=500, seed=seed)
        if "synthetic_override" in st.session_state and st.button("Reset to Default CSV"):
            del st.session_state["synthetic_override"]

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
    elif "synthetic_override" in st.session_state:
        raw_df = st.session_state["synthetic_override"]
    else:
        raw_df = get_default_data()

    clean_df = clean_dataset(raw_df)
    reg_model, clf_model, metrics = get_trained_models(clean_df, test_size, seed, model_name)

    # Top Hero Section matching the reference showcase
    hero_left, hero_right = st.columns([2.2, 1.0])
    with hero_left:
        st.markdown(
            """
            <div class="hero-badge">ML Classification &amp; Scientific Computing Project</div>
            <h1 class="hero-title">Student Performance <span>Predictor</span></h1>
            <p class="hero-subtitle">Predicting Student Outcomes with Machine Learning &amp; Scientific Computing</p>
            """,
            unsafe_allow_html=True,
        )
    with hero_right:
        st.markdown(
            """
            <div style="padding-top:1.1rem;text-align:right;">
                <span class="tech-pill">🐍 Python</span>
                <span class="tech-pill">🤖 Scikit-learn</span>
                <span class="tech-pill">🐼 Pandas</span>
                <span class="tech-pill">🔢 NumPy &amp; SciPy</span>
                <span class="tech-pill">📊 Plotly</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Overview & Predictor",
        "Dataset & EDA",
        "Model Evaluation & JSON",
        "Scientific Computing Labs",
    ])

    with tab1:
        render_main_dashboard_tab(clean_df, reg_model, clf_model, metrics, model_name)
    with tab2:
        render_eda_tab(raw_df, clean_df)
    with tab3:
        render_evaluation_tab(metrics)
    with tab4:
        render_scientific_tab(clean_df)


if __name__ == "__main__":
    main()
