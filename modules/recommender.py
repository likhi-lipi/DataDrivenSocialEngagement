"""
Module 5: Engagement Optimization Recommender
Rule-based + ML-backed engine that recommends content strategy.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


# ── Utility ──────────────────────────────────────────────────────────────────

def _top_n(df: pd.DataFrame, group_col: str, metric: str = "total_engagement", n: int = 3):
    return (df.groupby(group_col)[metric]
              .mean()
              .sort_values(ascending=False)
              .head(n)
              .reset_index())


# ── Core recommender ─────────────────────────────────────────────────────────

def generate_recommendations(df: pd.DataFrame) -> dict:
    metric = "total_engagement"

    # Best topic
    top_topics = _top_n(df, "topic", metric, 5)

    # Best posting time (hour bucket)
    hour_perf = df.groupby("hour")[metric].mean()
    best_hour = int(hour_perf.idxmax())
    best_time = f"{best_hour:02d}:00"

    # Best content format
    top_format = _top_n(df, "content_type", metric, 3)

    # Caption style proxy: posts with high save-to-share are "thought-provoking" captions
    df["caption_style"] = pd.cut(
        df["save_to_share"],
        bins=[-1, 0.5, 1.0, 999],
        labels=["Entertaining","Thought-Provoking","Information-Dense"]
    )
    top_caption = _top_n(df, "caption_style", metric, 1)

    # Best video duration proxy: Short Video vs Long Video
    vid_df = df[df["content_type"].isin(["Short Video","Long Video","Reel"])]
    best_format_for_video = vid_df.groupby("content_type")[metric].mean().idxmax()
    vid_length_map = {"Short Video":"< 60 seconds","Long Video":"> 5 minutes","Reel":"15–30 seconds"}
    best_duration = vid_length_map.get(best_format_for_video, "30–60 seconds")

    recs = {
        "best_topics": top_topics["topic"].tolist(),
        "best_posting_time": best_time,
        "best_posting_hour_range": f"{best_hour:02d}:00 – {(best_hour+2)%24:02d}:00",
        "best_content_format": top_format["content_type"].tolist(),
        "best_caption_style": top_caption["caption_style"].iloc[0],
        "best_video_duration": best_duration,
        "high_engagement_threshold": int(df[metric].quantile(0.75)),
        "top_retention_topics": _top_n(df, "topic", "retention_rate", 3)["topic"].tolist(),
        "insights": _build_insights(df, metric, best_hour)
    }
    return recs


def _build_insights(df, metric, best_hour):
    insights = []

    avg_eng = df[metric].mean()
    hi_ret  = df[df["retention_rate"] >= 70][metric].mean()
    if hi_ret > avg_eng:
        pct = round((hi_ret - avg_eng) / avg_eng * 100, 1)
        insights.append(f"Posts with retention ≥70% get {pct}% more engagement on average.")

    save_corr = df["saves"].corr(df["total_engagement"])
    if save_corr > 0.6:
        insights.append(f"Saves are strongly correlated with total engagement (r={save_corr:.2f}). Prioritise save-worthy content.")

    hour_max = df.groupby("hour")[metric].mean().idxmax()
    insights.append(f"Best time to post is {hour_max:02d}:00 – aim for 15 min before the hour.")

    top_t = df.groupby("topic")[metric].mean().idxmax()
    insights.append(f"Topic '{top_t}' consistently drives highest engagement – double down here.")

    return insights


# ── ML-backed personalised recommendation ────────────────────────────────────

def ml_recommend(df: pd.DataFrame, target_topic: str = None, target_hour: int = None):
    """
    Predict expected engagement for a given topic + hour combination.
    Returns sorted dataframe of (topic, content_type, hour) → predicted_engagement.
    """
    le_topic   = LabelEncoder()
    le_ctype   = LabelEncoder()
    df = df.copy()
    df["topic_enc"] = le_topic.fit_transform(df["topic"])
    df["ctype_enc"] = le_ctype.fit_transform(df["content_type"])

    features = ["topic_enc","ctype_enc","hour","retention_rate"]
    X = df[features]
    y = df["total_engagement"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Build prediction grid
    topics       = df["topic"].unique()
    ctypes       = df["content_type"].unique()
    hours        = [7, 8, 9, 12, 18, 19, 20, 21]
    avg_retention= df["retention_rate"].mean()

    rows = []
    for t in topics:
        for c in ctypes:
            for h in hours:
                te = le_topic.transform([t])[0]
                ce = le_ctype.transform([c])[0]
                pred = model.predict([[te, ce, h, avg_retention]])[0]
                rows.append({"topic": t, "content_type": c, "hour": h,
                             "predicted_engagement": round(pred, 0)})

    grid = pd.DataFrame(rows).sort_values("predicted_engagement", ascending=False)

    if target_topic:
        grid = grid[grid["topic"] == target_topic]
    if target_hour is not None:
        grid = grid[grid["hour"] == target_hour]

    return grid.head(10)


# ── Charts ───────────────────────────────────────────────────────────────────

def recommender_charts(df: pd.DataFrame, recs: dict, save_dir=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Engagement Optimization Recommendations", fontsize=16, fontweight="bold")
    metric = "total_engagement"

    # 1. Top topics
    top_topics_df = df[df["topic"].isin(recs["best_topics"])]
    order = (top_topics_df.groupby("topic")[metric].mean()
             .reindex(recs["best_topics"]).sort_values(ascending=False))
    axes[0,0].barh(order.index[::-1], order.values[::-1], color="#6C63FF")
    axes[0,0].set_title("Recommended Topics")
    axes[0,0].set_xlabel("Avg Engagement")

    # 2. Hourly heatmap (hour vs content type)
    pivot = df.pivot_table(values=metric, index="content_type", columns="hour", aggfunc="mean")
    sns_ax = sns.heatmap(pivot, ax=axes[0,1], cmap="YlOrRd", fmt=".0f", annot=False)
    axes[0,1].set_title("Content Type × Hour Heatmap")
    axes[0,1].set_xlabel("Hour of Day")

    # 3. Caption style performance
    if "caption_style" not in df.columns:
        df["save_to_share"] = df["saves"] / df["shares"].replace(0, np.nan)
        df["caption_style"] = pd.cut(
            df["save_to_share"],
            bins=[-1, 0.5, 1.0, 999],
            labels=["Entertaining","Thought-Provoking","Information-Dense"]
        )
    cap_perf = df.groupby("caption_style")[metric].mean()
    axes[1,0].bar(cap_perf.index, cap_perf.values,
                  color=["#FF6584","#6BCB77","#FFD93D"])
    axes[1,0].set_title("Caption Style Performance")
    axes[1,0].set_ylabel("Avg Engagement")

    # 4. Retention vs engagement scatter + trend
    sample = df.sample(min(300, len(df)), random_state=1)
    axes[1,1].scatter(sample["retention_rate"], sample[metric],
                      alpha=0.4, color="#43C6AC", s=20)
    z = np.polyfit(sample["retention_rate"], sample[metric], 1)
    p = np.poly1d(z)
    xs = np.linspace(sample["retention_rate"].min(), sample["retention_rate"].max(), 100)
    axes[1,1].plot(xs, p(xs), color="red", linewidth=1.5, linestyle="--")
    axes[1,1].set_title("Retention Rate vs Engagement")
    axes[1,1].set_xlabel("Retention Rate (%)")
    axes[1,1].set_ylabel("Total Engagement")

    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "recommender.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Recommender charts saved.")


def print_recommendations(recs: dict):
    print("\n=== ENGAGEMENT OPTIMIZATION RECOMMENDATIONS ===")
    print(f"  Best Topics         : {', '.join(recs['best_topics'])}")
    print(f"  Best Posting Time   : {recs['best_posting_time']}")
    print(f"  Best Content Format : {', '.join(recs['best_content_format'])}")
    print(f"  Best Caption Style  : {recs['best_caption_style']}")
    print(f"  Best Video Duration : {recs['best_video_duration']}")
    print(f"  High-Eng Threshold  : {recs['high_engagement_threshold']:,} engagements")
    print("\n  Key Insights:")
    for i, insight in enumerate(recs["insights"], 1):
        print(f"    {i}. {insight}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_tracker import load_and_clean, init_database
    init_database()
    df   = load_and_clean()
    recs = generate_recommendations(df)
    print_recommendations(recs)
    recommender_charts(df, recs, save_dir="../screenshots")

    print("\nML-Backed Recommendations (Top 10 combos):")
    ml_grid = ml_recommend(df)
    print(ml_grid.to_string(index=False))
