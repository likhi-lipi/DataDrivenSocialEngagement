"""
Module 4: A/B Testing Framework
T-Tests, statistical significance, p-value analysis across content experiments.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

ALPHA = 0.05  # significance level


# ── Core A/B test ────────────────────────────────────────────────────────────

def ab_test(group_a: np.ndarray, group_b: np.ndarray,
            name_a: str = "A", name_b: str = "B",
            metric: str = "total_engagement") -> dict:
    """Two-sample independent t-test."""
    t_stat, p_value = stats.ttest_ind(group_a, group_b, equal_var=False)  # Welch's t-test
    significant = p_value < ALPHA

    # Effect size (Cohen's d)
    pooled_std = np.sqrt((group_a.std()**2 + group_b.std()**2) / 2)
    cohens_d   = (group_a.mean() - group_b.mean()) / pooled_std if pooled_std != 0 else 0

    winner = name_a if group_a.mean() > group_b.mean() else name_b

    result = {
        "experiment": f"{name_a} vs {name_b}",
        "metric": metric,
        f"mean_{name_a}": round(group_a.mean(), 2),
        f"mean_{name_b}": round(group_b.mean(), 2),
        "t_statistic": round(t_stat, 4),
        "p_value": round(p_value, 6),
        "significant": significant,
        "cohens_d": round(cohens_d, 4),
        "winner": winner if significant else "No significant difference",
        "confidence": f"{(1-ALPHA)*100:.0f}%"
    }
    return result


def run_all_experiments(df: pd.DataFrame) -> list:
    results = []
    metric  = "total_engagement"

    # ── Experiment 1: Short Video vs Long Video ──────────────────────────────
    short = df[df["content_type"] == "Short Video"][metric].values
    long  = df[df["content_type"] == "Long Video"][metric].values
    results.append(ab_test(short, long, "Short Video", "Long Video", metric))

    # ── Experiment 2: Reel vs Carousel (hook format proxy) ───────────────────
    reel     = df[df["content_type"] == "Reel"][metric].values
    carousel = df[df["content_type"] == "Carousel"][metric].values
    results.append(ab_test(reel, carousel, "Reel (Visual Hook)", "Carousel (Text Hook)", metric))

    # ── Experiment 3: Morning (6–11) vs Evening (17–22) ──────────────────────
    morning = df[df["hour"].between(6, 11)][metric].values
    evening = df[df["hour"].between(17, 22)][metric].values
    results.append(ab_test(morning, evening, "Morning Post", "Evening Post", metric))

    # ── Experiment 4: High retention (≥60%) vs Low retention ─────────────────
    hi_ret = df[df["retention_rate"] >= 60][metric].values
    lo_ret = df[df["retention_rate"] <  60][metric].values
    results.append(ab_test(hi_ret, lo_ret, "High Retention", "Low Retention", metric))

    # ── Experiment 5: Story vs other formats ─────────────────────────────────
    story  = df[df["content_type"] == "Story"][metric].values
    others = df[df["content_type"] != "Story"][metric].values
    results.append(ab_test(story, others, "Story", "Other Formats", metric))

    return results


def print_results(results: list):
    print("\n=== A/B TESTING RESULTS ===")
    print(f"Significance level α = {ALPHA}\n")
    for r in results:
        print(f"Experiment: {r['experiment']}")
        for k, v in r.items():
            if k != "experiment":
                print(f"   {k}: {v}")
        print()


def strategy_recommendations(results: list) -> dict:
    recs = {}
    for r in results:
        exp = r["experiment"]
        winner = r["winner"]
        sig    = r["significant"]
        pval   = r["p_value"]
        recs[exp] = {
            "recommendation": winner,
            "p_value": pval,
            "statistically_significant": sig,
            "action": f"Use '{winner}'" if sig else "More data needed – no clear winner"
        }
    return recs


def ab_charts(df: pd.DataFrame, results: list, save_dir=None):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("A/B Testing Results", fontsize=16, fontweight="bold")

    metric = "total_engagement"
    palette = ["#6C63FF","#FF6584","#43C6AC","#FFD93D","#6BCB77"]

    # 1. Content type comparison
    ct_means = df.groupby("content_type")[metric].mean().sort_values(ascending=False)
    bars = axes[0,0].bar(ct_means.index, ct_means.values,
                         color=palette[:len(ct_means)])
    axes[0,0].set_title("Avg Engagement: Content Type")
    axes[0,0].set_ylabel("Avg Engagement")
    axes[0,0].tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, ct_means.values):
        axes[0,0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+100,
                       f"{int(val):,}", ha="center", fontsize=8)

    # 2. Posting hour engagement line
    hour_eng = df.groupby("hour")[metric].mean()
    axes[0,1].plot(hour_eng.index, hour_eng.values, marker="o",
                   color="#6C63FF", linewidth=2)
    axes[0,1].axvspan(6, 11, alpha=0.15, color="#6BCB77", label="Morning")
    axes[0,1].axvspan(17, 22, alpha=0.15, color="#FF6584", label="Evening")
    axes[0,1].set_title("Engagement by Posting Hour")
    axes[0,1].set_xlabel("Hour")
    axes[0,1].legend(fontsize=8)

    # 3. Short vs Long video box
    short_data = df[df["content_type"]=="Short Video"][metric]
    long_data  = df[df["content_type"]=="Long Video"][metric]
    axes[0,2].boxplot([short_data, long_data], labels=["Short Video","Long Video"],
                      patch_artist=True,
                      boxprops=dict(facecolor="#6C63FF", alpha=0.6))
    axes[0,2].set_title("Short vs Long Video Engagement")
    axes[0,2].set_ylabel("Engagement")

    # 4. P-value significance chart
    exps   = [r["experiment"].replace(" vs ", "\nvs\n") for r in results]
    pvals  = [r["p_value"] for r in results]
    colours = ["#6BCB77" if p < ALPHA else "#FF6B6B" for p in pvals]
    axes[1,0].barh(exps, pvals, color=colours)
    axes[1,0].axvline(ALPHA, color="red", linestyle="--", label=f"α={ALPHA}")
    axes[1,0].set_title("P-Values Across Experiments")
    axes[1,0].set_xlabel("p-value")
    axes[1,0].legend(fontsize=8)

    # 5. Cohen's d effect sizes
    exps2   = [r["experiment"].replace(" vs ", "\nvs ") for r in results]
    effects = [abs(r["cohens_d"]) for r in results]
    axes[1,1].bar(range(len(effects)), effects, color="#FFD93D")
    axes[1,1].axhline(0.2, color="blue", linestyle="--", alpha=0.6, label="Small (0.2)")
    axes[1,1].axhline(0.5, color="orange", linestyle="--", alpha=0.6, label="Medium (0.5)")
    axes[1,1].axhline(0.8, color="red", linestyle="--", alpha=0.6, label="Large (0.8)")
    axes[1,1].set_xticks(range(len(exps2)))
    axes[1,1].set_xticklabels([f"Exp {i+1}" for i in range(len(exps2))], fontsize=8)
    axes[1,1].set_title("Effect Sizes (Cohen's d)")
    axes[1,1].legend(fontsize=7)

    # 6. Morning vs Evening distribution
    morning = df[df["hour"].between(6,11)][metric]
    evening = df[df["hour"].between(17,22)][metric]
    axes[1,2].hist(morning, bins=20, alpha=0.6, color="#6BCB77", label="Morning")
    axes[1,2].hist(evening, bins=20, alpha=0.6, color="#FF6584", label="Evening")
    axes[1,2].set_title("Morning vs Evening Engagement Distribution")
    axes[1,2].set_xlabel("Engagement")
    axes[1,2].legend()

    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "ab_testing.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("A/B testing charts saved.")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_tracker import load_and_clean, init_database
    init_database()
    df = load_and_clean()

    results = run_all_experiments(df)
    print_results(results)

    recs = strategy_recommendations(results)
    print("=== STRATEGY RECOMMENDATIONS ===")
    for exp, rec in recs.items():
        print(f"  {exp}: {rec['action']}")

    ab_charts(df, results, save_dir="../screenshots")
