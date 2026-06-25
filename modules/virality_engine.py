"""
Module 2: Virality Prediction Engine
Calculates viral scores, ranks content, and trains an ML prediction model.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import sqlite3
import os
import warnings
warnings.filterwarnings("ignore")

DB_PATH = os.path.join(os.path.dirname(__file__), "../database/social_engagement.db")


def compute_viral_score(df):
    """
    Viral Score = 0.4*Shares + 0.3*Saves + 0.1*Comments + 0.1*Likes + 0.1*RetentionRate
    Normalised to 0–100 scale.
    """
    raw_score = (
        0.4 * df["shares"] +
        0.3 * df["saves"] +
        0.1 * df["comments"] +
        0.1 * df["likes"] +
        0.1 * df["retention_rate"]
    )
    min_s, max_s = raw_score.min(), raw_score.max()
    df["viral_score"] = ((raw_score - min_s) / (max_s - min_s) * 100).round(2)
    df["viral_rank"]  = df["viral_score"].rank(ascending=False, method="min").astype(int)

    thresholds = df["viral_score"].quantile([0.25, 0.75])
    df["viral_tier"] = pd.cut(
        df["viral_score"],
        bins=[-1, thresholds[0.25], thresholds[0.75], 101],
        labels=["Low","Medium","High"]
    )
    return df


def topic_viral_ranking(df):
    topic_stats = df.groupby("topic").agg(
        avg_viral_score=("viral_score","mean"),
        total_viral_score=("viral_score","sum"),
        post_count=("post_id","count"),
        avg_shares=("shares","mean"),
        avg_saves=("saves","mean")
    ).round(2).sort_values("avg_viral_score", ascending=False).reset_index()
    print("\n=== TOP VIRAL TOPICS ===")
    print(topic_stats.head(10).to_string(index=False))
    return topic_stats


def top_viral_posts(df, n=10):
    cols = ["post_id","topic","content_type","viral_score","viral_rank","shares","saves","likes"]
    top = df.nlargest(n, "viral_score")[cols]
    print(f"\n=== TOP {n} VIRAL POSTS ===")
    print(top.to_string(index=False))
    return top


def train_virality_model(df):
    """Train Random Forest + GB ensemble to predict viral_score."""
    features = ["likes","shares","saves","comments","retention_rate","reach","impressions","hour"]
    cat_cols  = ["content_type","topic"]

    ml_df = df[features + cat_cols + ["viral_score"]].copy()
    for c in cat_cols:
        le = LabelEncoder()
        ml_df[c] = le.fit_transform(ml_df[c].astype(str))

    X = ml_df[features + cat_cols]
    y = ml_df["viral_score"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler  = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
        "Ridge Regression": Ridge(alpha=1.0)
    }

    results = {}
    best_model, best_r2 = None, -999
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)
        r2  = r2_score(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        cv   = cross_val_score(model, X_train_s, y_train, cv=5, scoring="r2").mean()
        results[name] = {"R2": round(r2,4), "RMSE": round(rmse,4), "CV_R2": round(cv,4)}
        print(f"  {name}: R²={r2:.4f}  RMSE={rmse:.2f}  CV_R²={cv:.4f}")
        if r2 > best_r2:
            best_r2, best_model = r2, model

    print(f"\nBest model: R²={best_r2:.4f}")
    return best_model, scaler, results


def virality_charts(df, topic_stats, save_dir=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Virality Analysis Dashboard", fontsize=16, fontweight="bold")

    # 1. Viral score distribution
    axes[0,0].hist(df["viral_score"], bins=30, color="#6C63FF", edgecolor="white", alpha=0.85)
    axes[0,0].set_title("Viral Score Distribution")
    axes[0,0].set_xlabel("Viral Score (0–100)")
    axes[0,0].set_ylabel("Count")

    # 2. Topic viral ranking
    top10 = topic_stats.head(10)
    axes[0,1].barh(top10["topic"][::-1], top10["avg_viral_score"][::-1],
                   color=sns.color_palette("plasma", 10))
    axes[0,1].set_title("Avg Viral Score by Topic")
    axes[0,1].set_xlabel("Avg Viral Score")

    # 3. Viral score by content type (box)
    content_groups = [df[df["content_type"]==ct]["viral_score"].values
                      for ct in df["content_type"].unique()]
    axes[1,0].boxplot(content_groups, labels=df["content_type"].unique(), patch_artist=True)
    axes[1,0].set_title("Viral Score by Content Type")
    axes[1,0].set_ylabel("Viral Score")
    axes[1,0].tick_params(axis="x", rotation=20)

    # 4. Shares vs Saves scatter (coloured by viral tier)
    colour_map = {"Low":"#FF6B6B","Medium":"#FFD93D","High":"#6BCB77"}
    for tier, colour in colour_map.items():
        mask = df["viral_tier"] == tier
        axes[1,1].scatter(df[mask]["shares"], df[mask]["saves"],
                          c=colour, label=tier, alpha=0.5, s=15)
    axes[1,1].set_title("Shares vs Saves (by Viral Tier)")
    axes[1,1].set_xlabel("Shares")
    axes[1,1].set_ylabel("Saves")
    axes[1,1].legend()

    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "virality_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Virality charts saved.")


def save_viral_scores_to_db(df):
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    for _, row in df.iterrows():
        cur.execute("""INSERT OR REPLACE INTO analytics (post_id, viral_score, sentiment_score, recommendation)
                       VALUES (?, ?, 0.0, '')""", (row["post_id"], row["viral_score"]))
    conn.commit()
    conn.close()
    print("Viral scores saved to DB.")


if __name__ == "__main__":
    from data_tracker import load_and_clean, init_database
    init_database()
    df = load_and_clean()
    df = compute_viral_score(df)
    topic_stats = topic_viral_ranking(df)
    top_viral_posts(df)
    print("\nTraining ML models...")
    train_virality_model(df)
    virality_charts(df, topic_stats, save_dir="../screenshots")
    save_viral_scores_to_db(df)
