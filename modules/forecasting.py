"""
Module 7: Trend Forecasting Module
Time series forecasting for engagement, topic growth, and hashtag trends.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


# ── Time Series Preparation ──────────────────────────────────────────────────

def prepare_time_series(df: pd.DataFrame):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["week"]  = df["date"].dt.to_period("W").apply(lambda r: r.start_time)
    df["month"] = df["date"].dt.to_period("M").apply(lambda r: r.start_time)

    weekly  = df.groupby("week").agg(
        total_engagement=("total_engagement","sum"),
        avg_viral_score=("viral_score","mean") if "viral_score" in df.columns else ("likes","mean"),
        post_count=("post_id","count"),
        avg_reach=("reach","mean")
    ).reset_index()

    monthly = df.groupby("month").agg(
        total_engagement=("total_engagement","sum"),
        post_count=("post_id","count"),
        avg_retention=("retention_rate","mean")
    ).reset_index()

    return weekly, monthly


# ── Polynomial Trend Forecasting ─────────────────────────────────────────────

def forecast_engagement(series: pd.Series, periods: int = 8, degree: int = 2):
    """
    Fit a polynomial regression on a time-indexed series and forecast `periods` ahead.
    Returns (fitted_values, forecast_values, forecast_index).
    """
    y = series.values
    X = np.arange(len(y)).reshape(-1, 1)

    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)

    model = LinearRegression()
    model.fit(X_poly, y)

    fitted = model.predict(X_poly)

    X_future = np.arange(len(y), len(y) + periods).reshape(-1, 1)
    X_future_poly = poly.transform(X_future)
    forecast = model.predict(X_future_poly)
    forecast = np.maximum(forecast, 0)  # no negative engagement

    return fitted, forecast, model


# ── Topic Growth Forecast ─────────────────────────────────────────────────────

def topic_growth_forecast(df: pd.DataFrame, top_n: int = 5):
    """Forecast engagement trajectory for top N topics."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").apply(lambda r: r.start_time)

    topic_monthly = (df.groupby(["topic","month"])["total_engagement"]
                     .sum().reset_index())

    top_topics = (df.groupby("topic")["total_engagement"]
                  .sum().nlargest(top_n).index.tolist())

    forecasts = {}
    for topic in top_topics:
        sub = topic_monthly[topic_monthly["topic"] == topic].set_index("month")
        sub = sub.resample("ME").sum().fillna(0)
        if len(sub) >= 3:
            _, fc, _ = forecast_engagement(sub["total_engagement"], periods=3)
            forecasts[topic] = {"history": sub["total_engagement"].values, "forecast": fc}
    return forecasts, top_topics


# ── Hashtag / Keyword Trend ──────────────────────────────────────────────────

def trending_topics_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Rank topics by month-over-month growth rate to predict rising trends."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)

    pivot = (df.groupby(["topic","month"])["total_engagement"]
             .sum().unstack(fill_value=0))

    if pivot.shape[1] < 2:
        return pd.DataFrame()

    last_col  = pivot.columns[-1]
    prev_col  = pivot.columns[-2]
    pivot["growth_rate"] = ((pivot[last_col] - pivot[prev_col]) /
                             pivot[prev_col].replace(0, 1) * 100).round(1)
    pivot["trend"] = pivot["growth_rate"].apply(
        lambda x: "📈 Rising" if x > 10 else ("📉 Declining" if x < -10 else "➡ Stable")
    )
    result = pivot[["growth_rate","trend"]].sort_values("growth_rate", ascending=False)
    print("\n=== TRENDING TOPIC PREDICTIONS ===")
    print(result.to_string())
    return result


# ── Charts ───────────────────────────────────────────────────────────────────

def forecasting_charts(df: pd.DataFrame, save_dir=None):
    weekly, monthly = prepare_time_series(df)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Trend Forecasting Dashboard", fontsize=16, fontweight="bold")

    # 1. Weekly engagement + forecast
    if len(weekly) >= 4:
        fitted, fc, _ = forecast_engagement(weekly["total_engagement"], periods=6)
        axes[0,0].plot(range(len(weekly)), weekly["total_engagement"].values,
                       label="Actual", color="#6C63FF", linewidth=2)
        axes[0,0].plot(range(len(weekly)), fitted,
                       label="Fitted", color="#FFD93D", linestyle="--")
        fc_x = range(len(weekly), len(weekly)+6)
        axes[0,0].plot(fc_x, fc, label="Forecast", color="#FF6584",
                       linestyle="--", marker="o")
        axes[0,0].fill_between(fc_x, fc*0.85, fc*1.15, alpha=0.15, color="#FF6584")
        axes[0,0].set_title("Weekly Engagement Forecast (6 weeks)")
        axes[0,0].set_xlabel("Week Index")
        axes[0,0].set_ylabel("Total Engagement")
        axes[0,0].legend()

    # 2. Monthly post count trend
    axes[0,1].bar(range(len(monthly)), monthly["post_count"], color="#43C6AC", alpha=0.8)
    axes[0,1].set_title("Monthly Post Count")
    axes[0,1].set_xticks(range(len(monthly)))
    axes[0,1].set_xticklabels([str(m)[:7] for m in monthly["month"]], rotation=45, fontsize=7)
    axes[0,1].set_ylabel("Posts")

    # 3. Topic growth race (top 5 cumulative)
    df2 = df.copy()
    df2["date"] = pd.to_datetime(df2["date"])
    df2["month"] = df2["date"].dt.to_period("M").apply(lambda r: r.start_time)
    top5 = df2.groupby("topic")["total_engagement"].sum().nlargest(5).index
    for topic in top5:
        sub = (df2[df2["topic"]==topic]
               .groupby("month")["total_engagement"].sum()
               .resample("ME").sum().cumsum())
        axes[1,0].plot(sub.index, sub.values, marker=".", label=topic, linewidth=1.5)
    axes[1,0].set_title("Cumulative Engagement Growth by Topic")
    axes[1,0].set_xlabel("Month")
    axes[1,0].legend(fontsize=7)
    axes[1,0].tick_params(axis="x", rotation=30)

    # 4. Retention trend
    if len(monthly) >= 3:
        fitted_ret, fc_ret, _ = forecast_engagement(monthly["avg_retention"], periods=3)
        axes[1,1].plot(range(len(monthly)), monthly["avg_retention"],
                       color="#6BCB77", linewidth=2, label="Actual")
        axes[1,1].plot(range(len(monthly)), fitted_ret,
                       color="#FFD93D", linestyle="--", label="Fitted")
        fc_x2 = range(len(monthly), len(monthly)+3)
        axes[1,1].plot(fc_x2, fc_ret, color="#FF6584",
                       linestyle="--", marker="^", label="Forecast")
        axes[1,1].set_title("Avg Retention Rate Forecast")
        axes[1,1].set_xlabel("Month Index")
        axes[1,1].set_ylabel("Retention Rate (%)")
        axes[1,1].legend()

    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "forecasting.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Forecasting charts saved.")


def print_forecast_summary(df: pd.DataFrame):
    weekly, monthly = prepare_time_series(df)
    if len(weekly) >= 4:
        _, fc, _ = forecast_engagement(weekly["total_engagement"], periods=4)
        print("\n=== ENGAGEMENT FORECAST (next 4 weeks) ===")
        for i, val in enumerate(fc, 1):
            print(f"  Week +{i}: {int(val):,} estimated engagements")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_tracker import load_and_clean, init_database
    from virality_engine import compute_viral_score
    init_database()
    df = load_and_clean()
    df = compute_viral_score(df)

    print_forecast_summary(df)
    trending_topics_prediction(df)
    forecasting_charts(df, save_dir="../screenshots")
