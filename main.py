"""
main.py — Data-Driven Social Engagement Initiative
Orchestrates all 7 modules end-to-end.
"""

import os
import sys

# Ensure modules are importable from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))

from data_tracker      import init_database, load_and_clean, save_to_db, run_eda, performance_report
from virality_engine   import compute_viral_score, topic_viral_ranking, top_viral_posts, \
                              train_virality_model, virality_charts, save_viral_scores_to_db
from sentiment_analyzer import run_sentiment_pipeline, topic_sentiment_report, sentiment_charts, \
                               save_sentiments_to_db
from ab_testing        import run_all_experiments, print_results, strategy_recommendations, ab_charts
from recommender       import generate_recommendations, print_recommendations, recommender_charts
from forecasting       import print_forecast_summary, trending_topics_prediction, forecasting_charts

SCREENSHOTS = os.path.join(os.path.dirname(__file__), "screenshots")
os.makedirs(SCREENSHOTS, exist_ok=True)


def main():
    print("=" * 60)
    print("  DATA-DRIVEN SOCIAL ENGAGEMENT INITIATIVE")
    print("  Full Pipeline Execution")
    print("=" * 60)

    # ── Module 1: Content Performance Tracker ─────────────────────
    print("\n[MODULE 1] Content Performance Tracker")
    init_database()
    df = load_and_clean()
    save_to_db(df)
    run_eda(df, save_dir=SCREENSHOTS)
    perf = performance_report(df)

    # ── Module 2: Virality Prediction Engine ──────────────────────
    print("\n[MODULE 2] Virality Prediction Engine")
    df = compute_viral_score(df)
    topic_stats = topic_viral_ranking(df)
    top_viral_posts(df)
    print("\nTraining ML virality model…")
    model, scaler, model_results = train_virality_model(df)
    virality_charts(df, topic_stats, save_dir=SCREENSHOTS)
    save_viral_scores_to_db(df)

    # ── Module 3: Sentiment Analyzer ──────────────────────────────
    print("\n[MODULE 3] Audience Sentiment Analyzer")
    comments_df = run_sentiment_pipeline()
    topic_report = topic_sentiment_report(comments_df, df)
    sentiment_charts(comments_df, topic_report, save_dir=SCREENSHOTS)
    save_sentiments_to_db(comments_df)

    # ── Module 4: A/B Testing Framework ──────────────────────────
    print("\n[MODULE 4] A/B Testing Framework")
    ab_results = run_all_experiments(df)
    print_results(ab_results)
    recs_ab = strategy_recommendations(ab_results)
    ab_charts(df, ab_results, save_dir=SCREENSHOTS)

    # ── Module 5: Engagement Optimization Recommender ─────────────
    print("\n[MODULE 5] Engagement Optimization Recommender")
    recs = generate_recommendations(df)
    print_recommendations(recs)
    recommender_charts(df, recs, save_dir=SCREENSHOTS)

    # ── Module 7: Trend Forecasting ───────────────────────────────
    print("\n[MODULE 7] Trend Forecasting")
    print_forecast_summary(df)
    trending_topics_prediction(df)
    forecasting_charts(df, save_dir=SCREENSHOTS)

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print(f"  Total Posts Analysed : {perf['total_posts']}")
    print(f"  Total Reach          : {perf['total_reach']:,}")
    print(f"  Top Topic            : {perf['top_topic']}")
    print(f"  Best Posting Hour    : {perf['best_posting_hour']:02d}:00")
    print(f"  Charts saved to      : {SCREENSHOTS}/")
    print("=" * 60)
    print("\nTo launch the dashboard:  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
