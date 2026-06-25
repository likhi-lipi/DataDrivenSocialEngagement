"""
Module 3: Audience Sentiment Analyzer
NLP pipeline: cleaning, tokenization, stopword removal, sentiment scoring.
Classifies comments as Positive/Neutral/Negative and Relatable/Non-Relatable.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import sqlite3
import os
from collections import Counter

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    NLTK_OK = True
except Exception:
    NLTK_OK = False

try:
    from textblob import TextBlob
    TB_OK = True
except Exception:
    TB_OK = False

DB_PATH = os.path.join(os.path.dirname(__file__), "../database/social_engagement.db")
COMMENTS_PATH = os.path.join(os.path.dirname(__file__), "../data/comments.csv")

RELATABLE_KEYWORDS = [
    "felt","seen","relate","describe","life","needed","exactly","same","me","crying",
    "share","resonat","understand","thought i was","only one","thank","save","connect",
    "hit","feel","struggled","perfect","changed","perspective","reminder","crying"
]


# ── Text cleaning ────────────────────────────────────────────────────────────

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_remove_stopwords(text):
    if NLTK_OK:
        tokens = word_tokenize(text)
        stop   = set(stopwords.words("english"))
        return [t for t in tokens if t not in stop and len(t) > 2]
    else:
        return text.split()


# ── Sentiment scoring ────────────────────────────────────────────────────────

def get_sentiment(text):
    """TextBlob polarity → Positive / Neutral / Negative."""
    if TB_OK:
        polarity = TextBlob(text).sentiment.polarity
    else:
        # Fallback: keyword counting
        pos_words = {"great","love","amazing","wonderful","excellent","happy","good","best","awesome"}
        neg_words = {"bad","hate","terrible","awful","horrible","worst","boring","waste","poor"}
        words = set(text.split())
        polarity = (len(words & pos_words) - len(words & neg_words)) * 0.3

    if polarity > 0.05:
        return "Positive", round(polarity, 4)
    elif polarity < -0.05:
        return "Negative", round(polarity, 4)
    else:
        return "Neutral", round(polarity, 4)


def get_relatability(text, tokens):
    score = sum(1 for kw in RELATABLE_KEYWORDS if kw in text)
    return "Relatable" if score >= 2 else "Non-Relatable"


# ── Pipeline ─────────────────────────────────────────────────────────────────

def run_sentiment_pipeline(filepath=COMMENTS_PATH):
    df = pd.read_csv(filepath)
    print(f"Processing {len(df)} comments…")

    df["cleaned_text"]   = df["comment_text"].apply(clean_text)
    df["tokens"]         = df["cleaned_text"].apply(tokenize_and_remove_stopwords)
    df[["sentiment_pred","polarity"]] = df["cleaned_text"].apply(
        lambda t: pd.Series(get_sentiment(t))
    )
    df["relatability"] = df.apply(
        lambda r: get_relatability(r["cleaned_text"], r["tokens"]), axis=1
    )

    # Use labelled ground truth if available, otherwise use prediction
    if "sentiment" in df.columns:
        df["sentiment_final"] = df["sentiment"]
    else:
        df["sentiment_final"] = df["sentiment_pred"]

    print("\n=== SENTIMENT DISTRIBUTION ===")
    print(df["sentiment_final"].value_counts())
    print("\n=== RELATABILITY ===")
    print(df["relatability"].value_counts())
    print(f"\nAvg polarity: {df['polarity'].mean():.4f}")
    return df


# ── Topic-wise sentiment ─────────────────────────────────────────────────────

def topic_sentiment_report(comments_df, posts_df):
    merged = comments_df.merge(
        posts_df[["post_id","topic"]], on="post_id", how="left"
    )
    report = merged.groupby(["topic","sentiment_final"]).size().unstack(fill_value=0)
    if "Positive" not in report.columns: report["Positive"] = 0
    if "Neutral"  not in report.columns: report["Neutral"]  = 0
    if "Negative" not in report.columns: report["Negative"] = 0
    report["positive_pct"] = (report["Positive"] / report.sum(axis=1) * 100).round(1)
    print("\n=== TOPIC-WISE SENTIMENT REPORT ===")
    print(report.sort_values("positive_pct", ascending=False).to_string())
    return report


# ── Word frequency ───────────────────────────────────────────────────────────

def top_words(df, sentiment=None, n=20):
    subset = df if sentiment is None else df[df["sentiment_final"]==sentiment]
    all_tokens = [t for tokens in subset["tokens"] for t in tokens]
    return Counter(all_tokens).most_common(n)


# ── Charts ───────────────────────────────────────────────────────────────────

def sentiment_charts(df, topic_report, save_dir=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Sentiment Analysis Dashboard", fontsize=16, fontweight="bold")

    # 1. Sentiment pie
    counts = df["sentiment_final"].value_counts()
    colours = ["#6BCB77","#FFD93D","#FF6B6B"]
    axes[0,0].pie(counts.values, labels=counts.index, colors=colours,
                  autopct="%1.1f%%", startangle=140)
    axes[0,0].set_title("Overall Sentiment Distribution")

    # 2. Relatability bar
    rel_counts = df["relatability"].value_counts()
    axes[0,1].bar(rel_counts.index, rel_counts.values, color=["#6C63FF","#FF6584"])
    axes[0,1].set_title("Relatable vs Non-Relatable")
    axes[0,1].set_ylabel("Count")

    # 3. Polarity histogram
    axes[1,0].hist(df["polarity"], bins=30, color="#43C6AC", edgecolor="white")
    axes[1,0].axvline(0, color="red", linestyle="--", alpha=0.7)
    axes[1,0].set_title("Polarity Score Distribution")
    axes[1,0].set_xlabel("Polarity (-1 = Negative, +1 = Positive)")

    # 4. Topic sentiment stacked bar
    top_topics = topic_report["positive_pct"].sort_values(ascending=False).head(10).index
    subset = topic_report.loc[top_topics, ["Positive","Neutral","Negative"]]
    subset.plot(kind="barh", stacked=True, ax=axes[1,1],
                color=["#6BCB77","#FFD93D","#FF6B6B"])
    axes[1,1].set_title("Topic-Wise Sentiment Breakdown")
    axes[1,1].set_xlabel("Comment Count")

    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "sentiment_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Sentiment charts saved.")


def save_sentiments_to_db(comments_df):
    conn = sqlite3.connect(DB_PATH)
    cols = ["comment_id","post_id","comment_text","sentiment_final"]
    db_df = comments_df[cols].rename(columns={"sentiment_final":"sentiment"})
    db_df.to_sql("comments", conn, if_exists="replace", index=False)
    conn.close()
    print("Comments + sentiments saved to DB.")


if __name__ == "__main__":
    from data_tracker import load_and_clean, init_database
    init_database()
    posts_df    = load_and_clean()
    comments_df = run_sentiment_pipeline()
    topic_sentiment_report(comments_df, posts_df)

    print("\nTop positive words:", top_words(comments_df, "Positive", 10))
    print("Top negative words:", top_words(comments_df, "Negative", 10))

    sentiment_charts(comments_df,
                     topic_sentiment_report(comments_df, posts_df),
                     save_dir="../screenshots")
    save_sentiments_to_db(comments_df)
