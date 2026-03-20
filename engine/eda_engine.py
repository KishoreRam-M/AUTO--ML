import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json


def create_chart_json(fig, title, headline, description, why_it_matters, action):
    return {
        "chart": json.loads(fig.to_json()),
        "title": title,
        "headline": headline,
        "description": description,
        "why_it_matters": why_it_matters,
        "action": action,
    }


def target_distribution(df, target_col, problem_type):
    target = df[target_col]

    if "classification" in problem_type:
        vc = target.value_counts()
        fig = px.bar(
            x=vc.index.astype(str), y=vc.values,
            labels={"x": target_col, "y": "Count"},
            color=vc.index.astype(str),
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            font=dict(family="Inter"),
        )
        imbalance = vc.max() / vc.min() if vc.min() > 0 else float("inf")
        headline = f"Class distribution shows {imbalance:.1f}:1 imbalance ratio"
        action = "Apply class balancing strategies" if imbalance > 3 else "No rebalancing needed"
    else:
        fig = px.histogram(
            df, x=target_col, nbins=50,
            color_discrete_sequence=["#00d4aa"],
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter"),
        )
        skew = target.skew()
        headline = f"Target distribution is {'right-skewed' if skew > 1 else 'left-skewed' if skew < -1 else 'approximately normal'} (skewness={skew:.2f})"
        action = "Apply log transform" if abs(skew) > 1 else "No transformation needed"

    return create_chart_json(
        fig,
        title="Target Variable Deep Dive",
        headline=headline,
        description=f"Distribution of '{target_col}' across {len(df)} records",
        why_it_matters="Target distribution shapes every modeling decision — from metric selection to sampling strategy",
        action=action,
    )


def correlation_matrix(df, target_col):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        return None

    display_cols = numeric_cols[:20]
    corr = df[display_cols].corr()

    fig = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
        height=600,
    )

    if target_col in display_cols:
        target_corrs = corr[target_col].drop(target_col).abs().sort_values(ascending=False)
        top_feature = target_corrs.index[0] if len(target_corrs) > 0 else "N/A"
        top_corr = target_corrs.iloc[0] if len(target_corrs) > 0 else 0
        headline = f"'{top_feature}' has strongest correlation ({top_corr:.2f}) with target"
    else:
        headline = "Feature correlation landscape reveals multicollinearity patterns"

    return create_chart_json(
        fig,
        title="Revenue/Value Driver Correlation Matrix",
        headline=headline,
        description=f"Pearson correlations across {len(display_cols)} numeric features",
        why_it_matters="High correlations identify key drivers; multicollinearity between features can destabilize models",
        action="Remove redundant features with |r| > 0.95; prioritize top correlated features for business focus",
    )


def feature_vs_target(df, target_col, problem_type, top_features):
    charts = []
    for feat_info in top_features[:4]:
        feat = feat_info["feature"]
        if feat not in df.columns:
            continue

        try:
            if pd.api.types.is_numeric_dtype(df[feat]) and "classification" in problem_type:
                fig = px.box(
                    df, x=target_col, y=feat,
                    color=df[target_col].astype(str),
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
            elif pd.api.types.is_numeric_dtype(df[feat]):
                fig = px.scatter(
                    df.sample(min(2000, len(df))), x=feat, y=target_col,
                    trendline="ols",
                    color_discrete_sequence=["#00d4aa"],
                    opacity=0.5,
                )
            else:
                continue

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter"),
                showlegend=False,
            )

            charts.append(create_chart_json(
                fig,
                title=f"{feat} vs {target_col}",
                headline=f"'{feat}' shows {feat_info['strength']} signal strength for predicting {target_col}",
                description=f"Relationship between {feat} and target variable",
                why_it_matters=f"This feature contributes {feat_info['strength'].lower()} predictive power to the model",
                action=f"{'Prioritize this variable in business interventions' if feat_info['strength'] == 'HIGH' else 'Monitor as secondary driver'}",
            ))
        except Exception:
            continue

    return charts


def missing_value_heatmap(df):
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if len(missing) == 0:
        return None

    fig = px.bar(
        x=missing.index, y=missing.values,
        labels={"x": "Column", "y": "Missing Count"},
        color=missing.values,
        color_continuous_scale="Reds",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
    )

    total_missing = missing.sum()
    total_cells = df.shape[0] * df.shape[1]

    return create_chart_json(
        fig,
        title="Data Quality — Missing Value Map",
        headline=f"{total_missing:,} missing values across {len(missing)} columns ({total_missing/total_cells*100:.1f}% of all data)",
        description="Missing value count by column, sorted by severity",
        why_it_matters="Missing data patterns reveal data collection gaps and may indicate structural business issues",
        action="Investigate root cause of missingness in top columns before imputation",
    )


def numeric_distributions(df, target_col):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target_col][:8]

    if not numeric_cols:
        return None

    n_cols = min(4, len(numeric_cols))
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols

    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=numeric_cols)

    for i, col in enumerate(numeric_cols):
        row = i // n_cols + 1
        c = i % n_cols + 1
        fig.add_trace(
            go.Histogram(x=df[col].dropna(), name=col, marker_color="#00d4aa", opacity=0.7),
            row=row, col=c,
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
        showlegend=False,
        height=250 * n_rows,
    )

    return create_chart_json(
        fig,
        title="Feature Distribution Overview",
        headline="Numeric feature distributions reveal skewness and potential transformation needs",
        description=f"Histograms for {len(numeric_cols)} numeric features",
        why_it_matters="Distribution shapes guide preprocessing decisions — skewed features may need log transforms",
        action="Apply appropriate transforms based on skewness before model training",
    )


def run_eda(df, target_col, problem_type, top_signals):
    charts = []

    target_chart = target_distribution(df, target_col, problem_type)
    charts.append(target_chart)

    corr_chart = correlation_matrix(df, target_col)
    if corr_chart:
        charts.append(corr_chart)

    feat_charts = feature_vs_target(df, target_col, problem_type, top_signals)
    charts.extend(feat_charts)

    missing_chart = missing_value_heatmap(df)
    if missing_chart:
        charts.append(missing_chart)

    dist_chart = numeric_distributions(df, target_col)
    if dist_chart:
        charts.append(dist_chart)

    return charts
