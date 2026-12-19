"""ML Models — Comparison Page."""

import os, json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils.chart_helpers import (
    grouped_bar, confusion_matrix_fig, roc_curve_fig,
    bar_chart, SPORT_PALETTE,
)
from utils.ml_pipeline import load_report

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
)


def show():
    st.markdown("# 🤖 Machine Learning — Model Comparison")

    # ── Check models trained ──────────────────────────────────────────────────
    report_path = os.path.join(MODELS_DIR, "model_report.json")
    if not os.path.exists(report_path):
        st.warning("Models not yet trained. Training now…")
        _train_on_demand()

    report = load_report()
    lr = report["logistic_regression"]
    rf = report["random_forest"]

    # ── Problem description ───────────────────────────────────────────────────
    st.markdown(f"""
    <div class="info-box">
      <strong>Prediction Problem:</strong> Binary classification — predict which team wins
      a cricket match.<br>
      <strong>Target:</strong> 1 = Team 1 wins, 0 = Team 2 wins<br>
      <strong>Features:</strong> Match format, toss outcome, team identity,
      historical win rates, venue batting-first win rate, season. Predictions are post-toss.<br>
      <strong>Split:</strong> Chronological by match date · Expanding-window walk-forward cross-validation<br>
      <strong>Date cut:</strong> Train through {report['train_end_date']}; test from {report['test_start_date']}<br>
      <strong>Probability calibration:</strong> Not implemented; shown scores are not calibrated confidence estimates.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="display:flex;gap:16px;margin:12px 0;">
      <div style="background:#1A1E2E;border-radius:8px;padding:10px 16px;flex:1;
                  border-left:3px solid #666;">
        <p style="color:#888;font-size:11px;margin:0;">TRAINING SAMPLES</p>
        <p style="color:#FFF;font-size:1.2rem;font-weight:700;margin:2px 0;">
          {report['train_size']:,}</p>
      </div>
      <div style="background:#1A1E2E;border-radius:8px;padding:10px 16px;flex:1;
                  border-left:3px solid #666;">
        <p style="color:#888;font-size:11px;margin:0;">TEST SAMPLES</p>
        <p style="color:#FFF;font-size:1.2rem;font-weight:700;margin:2px 0;">
          {report['test_size']:,}</p>
      </div>
      <div style="background:#1A1E2E;border-radius:8px;padding:10px 16px;flex:1;
                  border-left:3px solid #666;">
        <p style="color:#888;font-size:11px;margin:0;">CLASS BALANCE</p>
        <p style="color:#FFF;font-size:1.2rem;font-weight:700;margin:2px 0;">
          {report['class_balance']:.1%}</p>
      </div>
      <div style="background:#1A1E2E;border-radius:8px;padding:10px 16px;flex:1;
                  border-left:3px solid #666;">
        <p style="color:#888;font-size:11px;margin:0;">FEATURES USED</p>
        <p style="color:#FFF;font-size:1.2rem;font-weight:700;margin:2px 0;">
          {len(report['feature_names'])}</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Comparison Table ──────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Model Performance Comparison</p>',
                unsafe_allow_html=True)

    metrics_table = pd.DataFrame({
        "Metric":    ["Accuracy","Precision","Recall","F1 Score","ROC-AUC",
                      "CV Accuracy (mean)","CV Accuracy (±std)"],
        "Logistic Regression": [
            f"{lr['accuracy']:.4f}",
            f"{lr['precision']:.4f}",
            f"{lr['recall']:.4f}",
            f"{lr['f1']:.4f}",
            f"{lr['roc_auc']:.4f}",
            f"{lr['cv_accuracy_mean']:.4f}",
            f"± {lr['cv_accuracy_std']:.4f}",
        ],
        "Random Forest": [
            f"{rf['accuracy']:.4f}",
            f"{rf['precision']:.4f}",
            f"{rf['recall']:.4f}",
            f"{rf['f1']:.4f}",
            f"{rf['roc_auc']:.4f}",
            f"{rf['cv_accuracy_mean']:.4f}",
            f"± {rf['cv_accuracy_std']:.4f}",
        ],
    })

    # Styled HTML table
    def highlight_better(lr_val, rf_val, higher_better=True):
        try:
            lv = float(lr_val.replace("±","").strip())
            rv = float(rf_val.replace("±","").strip())
            if higher_better:
                lc = "#2ECC71" if lv >= rv else "#E74C3C"
                rc = "#2ECC71" if rv >= lv else "#E74C3C"
            else:
                lc = "#2ECC71" if lv <= rv else "#E74C3C"
                rc = "#2ECC71" if rv <= lv else "#E74C3C"
            return lc, rc
        except:
            return "#ccc", "#ccc"

    table_html = """
    <table style="width:100%;border-collapse:collapse;font-size:14px;margin:12px 0;">
      <tr style="background:#1A1E2E;">
        <th style="padding:12px 16px;color:#888;text-align:left;border-bottom:1px solid #2A2E3E;">
          Metric</th>
        <th style="padding:12px 16px;color:#00D4FF;text-align:center;border-bottom:1px solid #2A2E3E;">
          Logistic Regression</th>
        <th style="padding:12px 16px;color:#FF6B35;text-align:center;border-bottom:1px solid #2A2E3E;">
          Random Forest</th>
      </tr>
    """
    for _, row in metrics_table.iterrows():
        lc, rc = highlight_better(row["Logistic Regression"], row["Random Forest"])
        table_html += f"""
      <tr style="border-bottom:1px solid #1A1E2E;">
        <td style="padding:10px 16px;color:#ccc;">{row['Metric']}</td>
        <td style="padding:10px 16px;color:{lc};text-align:center;font-weight:600;">
          {row['Logistic Regression']}</td>
        <td style="padding:10px 16px;color:{rc};text-align:center;font-weight:600;">
          {row['Random Forest']}</td>
      </tr>"""
    table_html += "</table>"
    st.markdown(table_html, unsafe_allow_html=True)

    # ── Bar chart comparison ───────────────────────────────────────────────────
    st.markdown('<p class="section-header">Visual Metric Comparison</p>',
                unsafe_allow_html=True)

    metric_labels = ["Accuracy","Precision","Recall","F1 Score","ROC-AUC"]
    lr_vals = [lr["accuracy"], lr["precision"], lr["recall"], lr["f1"], lr["roc_auc"]]
    rf_vals = [rf["accuracy"], rf["precision"], rf["recall"], rf["f1"], rf["roc_auc"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Logistic Regression", x=metric_labels, y=lr_vals,
                         marker_color=SPORT_PALETTE[0],
                         text=[f"{v:.4f}" for v in lr_vals],
                         textposition="outside"))
    fig.add_trace(go.Bar(name="Random Forest", x=metric_labels, y=rf_vals,
                         marker_color=SPORT_PALETTE[1],
                         text=[f"{v:.4f}" for v in rf_vals],
                         textposition="outside"))
    fig.update_layout(
        barmode="group", height=400, yaxis=dict(range=[0, 1.1]),
        paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=50,b=40),
        title=dict(text="Model Metrics Comparison",font=dict(color="#FFF",size=15)),
    )
    fig.update_xaxes(gridcolor="#2A2E3E")
    fig.update_yaxes(gridcolor="#2A2E3E")
    st.plotly_chart(fig, use_container_width=True)

    # ── Confusion matrices ────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Confusion Matrices</p>',
                unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        cm_lr = np.array(lr["confusion_matrix"])
        fig = confusion_matrix_fig(cm_lr, ["Team2 Wins","Team1 Wins"],
                                   title="Logistic Regression — Confusion Matrix")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        cm_rf = np.array(rf["confusion_matrix"])
        fig = confusion_matrix_fig(cm_rf, ["Team2 Wins","Team1 Wins"],
                                   title="Random Forest — Confusion Matrix")
        st.plotly_chart(fig, use_container_width=True)

    # ── ROC Curves ────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">ROC Curves</p>',
                unsafe_allow_html=True)

    fpr_dict = {
        "Logistic Regression": lr["roc_fpr"],
        "Random Forest":       rf["roc_fpr"],
    }
    tpr_dict = {
        "Logistic Regression": lr["roc_tpr"],
        "Random Forest":       rf["roc_tpr"],
    }
    auc_dict = {
        "Logistic Regression": lr["roc_auc"],
        "Random Forest":       rf["roc_auc"],
    }
    fig = roc_curve_fig(fpr_dict, tpr_dict, auc_dict,
                        title="ROC Curve — Both Models")
    st.plotly_chart(fig, use_container_width=True)

    # ── Feature Importance ────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Feature Importance</p>',
                unsafe_allow_html=True)

    col_c, col_d = st.columns(2)
    feat_names = report["feature_names"]

    with col_c:
        lr_imp_df = pd.DataFrame({
            "Feature":    feat_names,
            "Importance": lr["feature_importances"],
        }).sort_values("Importance", ascending=True)
        fig = bar_chart(lr_imp_df, x="Importance", y="Feature",
                        title="LR — Coefficient Magnitudes (Feature Importance)",
                        orientation="h", height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        rf_imp_df = pd.DataFrame({
            "Feature":    feat_names,
            "Importance": rf["feature_importances"],
        }).sort_values("Importance", ascending=True)
        fig = bar_chart(rf_imp_df, x="Importance", y="Feature",
                        title="RF — Feature Importances (Gini)",
                        orientation="h", height=380)
        st.plotly_chart(fig, use_container_width=True)

    # ── Cross-validation scores ────────────────────────────────────────────────
    st.markdown('<p class="section-header">Cross-Validation Summary</p>',
                unsafe_allow_html=True)
    cv_df = pd.DataFrame({
        "Model":        ["Logistic Regression", "Random Forest"],
        "CV Mean Acc":  [lr["cv_accuracy_mean"], rf["cv_accuracy_mean"]],
        "CV Std":       [lr["cv_accuracy_std"],  rf["cv_accuracy_std"]],
    })
    fig = go.Figure()
    for _, row in cv_df.iterrows():
        fig.add_trace(go.Bar(
            name=row["Model"],
            x=[row["Model"]],
            y=[row["CV Mean Acc"]],
            error_y=dict(type="data", array=[row["CV Std"]], visible=True),
            marker_color=SPORT_PALETTE[0] if "Logistic" in row["Model"] else SPORT_PALETTE[1],
            text=[f"{row['CV Mean Acc']:.4f}"],
            textposition="outside",
        ))
    fig.update_layout(
        height=360, yaxis=dict(range=[0, 1.0]),
        paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        font=dict(color="#E0E0E0"), margin=dict(l=40,r=20,t=50,b=40),
        showlegend=False,
        title=dict(text="5-Fold CV Accuracy (mean ± std)",
                   font=dict(color="#FFF",size=14)),
    )
    fig.update_yaxes(gridcolor="#2A2E3E")
    st.plotly_chart(fig, use_container_width=True)

    # ── Model interpretation ───────────────────────────────────────────────────
    st.markdown('<p class="section-header">Model Analysis & Interpretation</p>',
                unsafe_allow_html=True)

    better_acc = "Logistic Regression" if lr["accuracy"] > rf["accuracy"] else "Random Forest"
    better_auc = "Logistic Regression" if lr["roc_auc"] > rf["roc_auc"] else "Random Forest"
    best_feature_lr = feat_names[np.argmax(lr["feature_importances"])]
    best_feature_rf = feat_names[np.argmax(rf["feature_importances"])]

    st.markdown(f"""
    <div style="background:#1A1E2E;border-radius:10px;padding:20px;margin:8px 0;">
      <h4 style="color:#00D4FF;margin-top:0;">🔍 Key Findings</h4>
      <ul style="color:#ccc;font-size:14px;line-height:1.8;">
        <li>
          <strong>Best accuracy:</strong> {better_acc}
          (LR: {lr['accuracy']:.4f}, RF: {rf['accuracy']:.4f})
        </li>
        <li>
          <strong>Best ROC-AUC:</strong> {better_auc}
          (LR: {lr['roc_auc']:.4f}, RF: {rf['roc_auc']:.4f})
        </li>
        <li>
          <strong>Most important feature (LR):</strong> {best_feature_lr}
        </li>
        <li>
          <strong>Most important feature (RF):</strong> {best_feature_rf}
        </li>
        <li>
          <strong>Interpretation:</strong> Metrics use a chronological holdout and
          date-grouped walk-forward folds. Compare them only against baselines
          evaluated on the same dates; older shuffled-split scores are not comparable.
        </li>
      </ul>
    </div>
    """, unsafe_allow_html=True)


def _train_on_demand():
    """Triggered if models don't exist yet."""
    import pandas as pd, os
    PROC_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "processed"
    )
    from utils.ml_pipeline import train_models
    matches = pd.read_csv(os.path.join(PROC_DIR, "cricket_matches.csv"),
                          parse_dates=["date"])
    with st.spinner("Training ML models…"):
        train_models(matches)
    st.success("Models trained successfully!")
    st.rerun()
