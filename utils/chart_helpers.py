"""
Reusable Plotly chart helpers used across all pages.
"""
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

# ── Colour palette ────────────────────────────────────────────────────────────
COLORS = {
    "primary":   "#00D4FF",
    "secondary": "#FF6B35",
    "gold":      "#FFD700",
    "silver":    "#C0C0C0",
    "bronze":    "#CD7F32",
    "win":       "#2ECC71",
    "loss":      "#E74C3C",
    "neutral":   "#95A5A6",
}

SPORT_PALETTE = px.colors.qualitative.Bold
DARK_BG   = "#0E1117"
CARD_BG   = "#1A1E2E"
GRID_COLOR = "#2A2E3E"

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=DARK_BG,
    plot_bgcolor=DARK_BG,
    font=dict(color="#E0E0E0", family="Inter, sans-serif", size=13),
    margin=dict(l=40, r=20, t=50, b=40),
)

def _apply_layout(fig, title="", height=400):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#FFFFFF")),
        height=height,
        **LAYOUT_DEFAULTS,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False)
    return fig


# ── Bar Charts ────────────────────────────────────────────────────────────────

def bar_chart(df, x, y, title="", color=None, orientation="v", height=400, text=None):
    fig = px.bar(df, x=x, y=y, color=color,
                 orientation=orientation,
                 color_discrete_sequence=SPORT_PALETTE,
                 text=text)
    fig.update_traces(marker_line_width=0)
    if text:
        fig.update_traces(textposition="outside")
    return _apply_layout(fig, title, height)


def grouped_bar(df, x, y_cols, labels, title="", height=400):
    fig = go.Figure()
    for col, label, color in zip(y_cols, labels, SPORT_PALETTE):
        fig.add_trace(go.Bar(name=label, x=df[x], y=df[col],
                             marker_color=color))
    fig.update_layout(barmode="group")
    return _apply_layout(fig, title, height)


def stacked_bar(df, x, y_cols, labels, title="", height=400):
    fig = go.Figure()
    for col, label, color in zip(y_cols, labels, SPORT_PALETTE):
        fig.add_trace(go.Bar(name=label, x=df[x], y=df[col],
                             marker_color=color))
    fig.update_layout(barmode="stack")
    return _apply_layout(fig, title, height)


# ── Line Charts ───────────────────────────────────────────────────────────────

def line_chart(df, x, y, title="", color=None, markers=True, height=400):
    fig = px.line(df, x=x, y=y, color=color,
                  markers=markers,
                  color_discrete_sequence=SPORT_PALETTE)
    return _apply_layout(fig, title, height)


def multi_line(df, x, y_cols, labels, title="", height=400):
    fig = go.Figure()
    for col, label, color in zip(y_cols, labels, SPORT_PALETTE):
        fig.add_trace(go.Scatter(name=label, x=df[x], y=df[col],
                                 mode="lines+markers",
                                 line=dict(color=color, width=2)))
    return _apply_layout(fig, title, height)


# ── Pie / Donut ───────────────────────────────────────────────────────────────

def donut_chart(labels, values, title="", height=350):
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.45,
        marker=dict(colors=SPORT_PALETTE),
        textinfo="label+percent",
    ))
    return _apply_layout(fig, title, height)


# ── Scatter ───────────────────────────────────────────────────────────────────

def scatter_chart(df, x, y, title="", color=None, size=None,
                  hover_name=None, trendline=None, height=420):
    fig = px.scatter(df, x=x, y=y, color=color, size=size,
                     hover_name=hover_name,
                     trendline=trendline,
                     color_discrete_sequence=SPORT_PALETTE)
    return _apply_layout(fig, title, height)


# ── Heatmap ───────────────────────────────────────────────────────────────────

def heatmap(z_df, title="", height=450, colorscale="Blues"):
    fig = go.Figure(go.Heatmap(
        z=z_df.values,
        x=z_df.columns.tolist(),
        y=z_df.index.tolist(),
        colorscale=colorscale,
        showscale=True,
    ))
    return _apply_layout(fig, title, height)


# ── Radar / Spider ────────────────────────────────────────────────────────────

def radar_chart(categories, values_list, names, title="", height=420):
    """
    categories : list of str
    values_list: list of lists (one per trace)
    names      : list of str (trace names)
    """
    fig = go.Figure()
    cats = categories + [categories[0]]  # close the polygon
    for vals, name, color in zip(values_list, names, SPORT_PALETTE):
        v = list(vals) + [vals[0]]
        fig.add_trace(go.Scatterpolar(
            r=v, theta=cats, fill="toself",
            name=name, line_color=color,
        ))
    fig.update_layout(
        polar=dict(
            bgcolor=CARD_BG,
            radialaxis=dict(visible=True, gridcolor=GRID_COLOR,
                            color="#888"),
            angularaxis=dict(gridcolor=GRID_COLOR),
        )
    )
    return _apply_layout(fig, title, height)


# ── Waterfall / Win-Loss Trend ────────────────────────────────────────────────

def win_loss_bar(results: list, labels: list, title="Last 10 Matches", height=320):
    """results: list of 'W'/'L', labels: match labels."""
    colors = [COLORS["win"] if r == "W" else COLORS["loss"] for r in results]
    values = [1 if r == "W" else -1 for r in results]
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=results,
        textposition="outside",
    ))
    fig.update_layout(yaxis=dict(showticklabels=False, zeroline=True,
                                 zerolinecolor="#555", range=[-1.5, 1.5]))
    return _apply_layout(fig, title, height)


# ── Metric Card helper (returns HTML string) ──────────────────────────────────

def metric_card_html(label: str, value: str, sub: str = "", color: str = "#00D4FF") -> str:
    return f"""
    <div style="background:#1A1E2E;border-radius:10px;padding:16px 20px;
                border-left:4px solid {color};margin:4px 0;">
      <p style="margin:0;color:#888;font-size:12px;text-transform:uppercase;
                letter-spacing:1px;">{label}</p>
      <p style="margin:4px 0 2px 0;color:{color};font-size:26px;
                font-weight:700;line-height:1;">{value}</p>
      <p style="margin:0;color:#aaa;font-size:12px;">{sub}</p>
    </div>
    """


# ── Confusion Matrix ──────────────────────────────────────────────────────────

def confusion_matrix_fig(cm, labels, title="Confusion Matrix", height=380):
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=[f"Pred {l}" for l in labels],
        y=[f"True {l}" for l in labels],
        colorscale="Blues",
        showscale=False,
        text=cm,
        texttemplate="%{text}",
        textfont=dict(size=18, color="white"),
    ))
    return _apply_layout(fig, title, height)


# ── ROC Curve ─────────────────────────────────────────────────────────────────

def roc_curve_fig(fpr_dict, tpr_dict, auc_dict, title="ROC Curve", height=420):
    fig = go.Figure()
    for name, color in zip(fpr_dict.keys(), SPORT_PALETTE):
        fig.add_trace(go.Scatter(
            x=fpr_dict[name], y=tpr_dict[name],
            name=f"{name}  (AUC={auc_dict[name]:.3f})",
            mode="lines", line=dict(color=color, width=2),
        ))
    fig.add_trace(go.Scatter(
        x=[0,1], y=[0,1], mode="lines",
        line=dict(dash="dash", color="#555"), showlegend=False,
    ))
    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
    )
    return _apply_layout(fig, title, height)
