"""
Module 1: Content Performance Tracker
Handles data ingestion, cleaning, EDA, and performance metrics.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "../database/social_engagement.db")
DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/posts.csv")


# ── Database setup ──────────────────────────────────────────────────────────

def init_database():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript("""
    CREATE TABLE IF NOT EXISTS posts (
        post_id TEXT PRIMARY KEY,
        topic TEXT,
        content_type TEXT,
        likes INTEGER,
        shares INTEGER,
        saves INTEGER,
        comments INTEGER,
        retention_rate REAL,
        reach INTEGER,
        impressions INTEGER,
        posting_time TEXT,
        date TEXT
    );
    CREATE TABLE IF NOT EXISTS comments (
        comment_id TEXT PRIMARY KEY,
        post_id TEXT,
        comment_text TEXT,
        sentiment TEXT,
        FOREIGN KEY (post_id) REFERENCES posts(post_id)
    );
    CREATE TABLE IF NOT EXISTS analytics (
        analysis_id INTEGER PRIMARY KEY AUTOINCREMENT,
        post_id TEXT,
        viral_score REAL,
        sentiment_score REAL,
        recommendation TEXT,
        FOREIGN KEY (post_id) REFERENCES posts(post_id)
    );
    """)
    conn.commit()
    conn.close()
    print("Database initialised.")


# ── Data loading & cleaning ─────────────────────────────────────────────────

def load_and_clean(filepath=DATA_PATH):
    df = pd.read_csv(filepath)

    # Missing value handling
    numeric_cols = ["likes","shares","saves","comments","retention_rate","reach","impressions"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col].fillna(df[col].median(), inplace=True)

    df["topic"].fillna("Unknown", inplace=True)
    df["content_type"].fillna("Unknown", inplace=True)
    df["posting_time"].fillna("12:00", inplace=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df.dropna(subset=["date"], inplace=True)

    # Derived metrics
    df["total_engagement"] = df["likes"] + df["shares"] + df["saves"] + df["comments"]
    df["engagement_rate"]  = (df["total_engagement"] / df["reach"].replace(0, np.nan)).round(4)
    df["save_to_share"]    = (df["saves"] / df["shares"].replace(0, np.nan)).round(4)
    df["hour"]             = df["posting_time"].str.split(":").str[0].astype(int)
    df["month"]            = df["date"].dt.to_period("M").astype(str)

    print(f"Loaded {len(df)} posts | Nulls remaining: {df.isnull().sum().sum()}")
    return df


def save_to_db(df):
    conn = sqlite3.connect(DB_PATH)
    cols = ["post_id","topic","content_type","likes","shares","saves",
            "comments","retention_rate","reach","impressions","posting_time","date"]
    df_db = df[cols].copy()
    df_db["date"] = df_db["date"].astype(str)
    df_db.to_sql("posts", conn, if_exists="replace", index=False)
    conn.close()
    print("Posts saved to database.")


# ── EDA ─────────────────────────────────────────────────────────────────────

def run_eda(df, save_dir=None):
    print("\n=== EXPLORATORY DATA ANALYSIS ===")
    print(df[["likes","shares","saves","comments","retention_rate",
              "reach","impressions","total_engagement"]].describe().round(2))

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Content Performance – EDA Overview", fontsize=16, fontweight="bold")

    # 1. Engagement by content type
    ct_eng = df.groupby("content_type")["total_engagement"].mean().sort_values(ascending=False)
    axes[0,0].bar(ct_eng.index, ct_eng.values, color=sns.color_palette("viridis", len(ct_eng)))
    axes[0,0].set_title("Avg Engagement by Content Type")
    axes[0,0].set_ylabel("Avg Total Engagement")
    axes[0,0].tick_params(axis="x", rotation=20)

    # 2. Top topics by reach
    topic_reach = df.groupby("topic")["reach"].mean().sort_values(ascending=False).head(10)
    axes[0,1].barh(topic_reach.index, topic_reach.values, color=sns.color_palette("magma", 10))
    axes[0,1].set_title("Top 10 Topics by Avg Reach")
    axes[0,1].set_xlabel("Avg Reach")

    # 3. Posting hour vs engagement
    hour_eng = df.groupby("hour")["total_engagement"].mean()
    axes[0,2].plot(hour_eng.index, hour_eng.values, marker="o", color="#6C63FF", linewidth=2)
    axes[0,2].set_title("Posting Hour vs Avg Engagement")
    axes[0,2].set_xlabel("Hour of Day")
    axes[0,2].set_ylabel("Avg Engagement")

    # 4. Retention rate distribution
    axes[1,0].hist(df["retention_rate"], bins=25, color="#FF6584", edgecolor="white")
    axes[1,0].set_title("Retention Rate Distribution")
    axes[1,0].set_xlabel("Retention Rate (%)")

    # 5. Engagement correlation heatmap
    corr = df[["likes","shares","saves","comments","retention_rate","reach"]].corr()
    sns.heatmap(corr, ax=axes[1,1], annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    axes[1,1].set_title("Engagement Correlation Matrix")

    # 6. Monthly engagement trend
    monthly = df.groupby("month")["total_engagement"].sum().reset_index()
    axes[1,2].plot(monthly["month"], monthly["total_engagement"], marker="s", color="#43C6AC", linewidth=2)
    axes[1,2].set_title("Monthly Engagement Trend")
    axes[1,2].set_xlabel("Month")
    axes[1,2].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "eda_overview.png"), dpi=150, bbox_inches="tight")
        print("EDA chart saved.")
    plt.close()


def performance_report(df):
    report = {
        "total_posts": len(df),
        "total_reach": int(df["reach"].sum()),
        "total_engagement": int(df["total_engagement"].sum()),
        "avg_engagement_rate": round(df["engagement_rate"].mean(), 4),
        "avg_retention": round(df["retention_rate"].mean(), 2),
        "top_topic": df.groupby("topic")["total_engagement"].sum().idxmax(),
        "top_content_type": df.groupby("content_type")["total_engagement"].mean().idxmax(),
        "best_posting_hour": int(df.groupby("hour")["total_engagement"].mean().idxmax()),
    }
    print("\n=== PERFORMANCE REPORT ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    return report


if __name__ == "__main__":
    init_database()
    df = load_and_clean()
    save_to_db(df)
    run_eda(df, save_dir="../screenshots")
    performance_report(df)
