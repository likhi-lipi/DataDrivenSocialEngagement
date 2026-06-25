"""
Module 6: Growth Visualization Dashboard
Streamlit + Plotly interactive dashboard.
Run: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sqlite3
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../modules"))

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Social Engagement Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252b3b);
        border-radius: 12px; padding: 20px; text-align: center;
        border: 1px solid #2d3447;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #6C63FF; }
    .metric-label { font-size: 0.85rem; color: #8892a4; margin-top: 4px; }
    .section-header {
        font-size: 1.3rem; font-weight: 600; color: #e0e6f0;
        border-left: 4px solid #6C63FF; padding-left: 12px;
        margin: 24px 0 16px 0;
    }
    .stSelectbox > div > div { background-color: #1e2130; }
    div[data-testid="stMetricValue"] { color: #6C63FF; }
</style>
""", unsafe_allow_html=True)

COLOURS = {
    "primary":   "#6C63FF",
    "secondary": "#FF6584",
    "accent":    "#43C6AC",
    "warning":   "#FFD93D",
    "success":   "#6BCB77",
}
CHART_TEMPLATE = "plotly_dark"

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    base = os.path.dirname(__file__)
    posts_path    = os.path.join(base, "../data/posts.csv")
    comments_path = os.path.join(base, "../data/comments.csv")

    df = pd.read_csv(posts_path)
    df["date"] = pd.to_datetime(df["date"])

    numeric = ["likes","shares","saves","comments","retention_rate","reach","impressions"]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(df[c].median() if c in df.columns else 0)

    df["total_engagement"] = df["likes"] + df["shares"] + df["saves"] + df["comments"]
    df["engagement_rate"]  = (df["total_engagement"] / df["reach"].replace(0, np.nan)).round(4)
    df["save_to_share"]    = (df["saves"] / df["shares"].replace(0, np.nan)).round(4)
    df["hour"]             = df["posting_time"].str.split(":").str[0].astype(int)
    df["month"]            = df["date"].dt.to_period("M").astype(str)
    df["week"]             = df["date"].dt.to_period("W").astype(str)

    raw_score = 0.4*df["shares"] + 0.3*df["saves"] + 0.1*df["comments"] + \
                0.1*df["likes"]  + 0.1*df["retention_rate"]
    mn, mx = raw_score.min(), raw_score.max()
    df["viral_score"] = ((raw_score - mn) / (mx - mn) * 100).round(2)

    cdf = pd.read_csv(comments_path)

    return df, cdf


df, cdf = load_data()


# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/combo-chart.png", width=60)
    st.title("Filters")

    all_topics = sorted(df["topic"].unique())
    topics_sel = st.multiselect("Topics", all_topics, default=all_topics)

    all_ctypes = sorted(df["content_type"].unique())
    ctypes_sel = st.multiselect("Content Type", all_ctypes, default=all_ctypes)

    date_min = df["date"].min().date()
    date_max = df["date"].max().date()
    date_range = st.date_input("Date Range", value=(date_min, date_max),
                                min_value=date_min, max_value=date_max)

    st.divider()
    st.caption("Data-Driven Social Engagement Initiative")
    st.caption(f"Dataset: {len(df):,} posts · {len(cdf):,} comments")

# ── Apply filters ─────────────────────────────────────────────────────────────
mask = (
    df["topic"].isin(topics_sel) &
    df["content_type"].isin(ctypes_sel) &
    (df["date"].dt.date >= date_range[0]) &
    (df["date"].dt.date <= date_range[1])
)
fdf = df[mask]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(135deg,#1a1f35,#252b3b);
            border-radius:16px;padding:28px 32px;margin-bottom:24px;
            border:1px solid #2d3447;">
  <h1 style="margin:0;color:#e0e6f0;font-size:1.9rem;">
    📊 Social Engagement Analytics
  </h1>
  <p style="margin:6px 0 0;color:#8892a4;font-size:0.95rem;">
    Data-Driven Social Engagement Initiative — Full Analytics Dashboard
  </p>
</div>
""", unsafe_allow_html=True)

# ── KPI Cards ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5, c6 = st.columns(6)
kpis = [
    (c1, "Total Posts",      f"{len(fdf):,}",                    "📝"),
    (c2, "Total Engagement", f"{fdf['total_engagement'].sum():,.0f}", "🔥"),
    (c3, "Total Reach",      f"{fdf['reach'].sum():,.0f}",        "👁"),
    (c4, "Avg Viral Score",  f"{fdf['viral_score'].mean():.1f}",  "⚡"),
    (c5, "Avg Retention",    f"{fdf['retention_rate'].mean():.1f}%", "🎯"),
    (c6, "Avg Eng Rate",     f"{fdf['engagement_rate'].mean():.3f}", "📈"),
]
for col, label, val, icon in kpis:
    with col:
        st.markdown(f"""
        <div class="metric-card">
          <div style="font-size:1.5rem;">{icon}</div>
          <div class="metric-value">{val}</div>
          <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Growth trend + Topic performance ────────────────────────────────────
st.markdown('<div class="section-header">📈 Growth Trends</div>', unsafe_allow_html=True)
col1, col2 = st.columns([2, 1])

with col1:
    monthly = fdf.groupby("month").agg(
        total_engagement=("total_engagement","sum"),
        post_count=("post_id","count"),
        avg_reach=("reach","mean")
    ).reset_index().sort_values("month")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=monthly["month"], y=monthly["total_engagement"],
        name="Total Engagement", line=dict(color=COLOURS["primary"], width=3),
        fill="tozeroy", fillcolor="rgba(108,99,255,0.15)"
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=monthly["month"], y=monthly["post_count"],
        name="Post Count", line=dict(color=COLOURS["warning"], width=2, dash="dot"),
        mode="lines+markers"
    ), secondary_y=True)
    fig.update_layout(template=CHART_TEMPLATE, height=320,
                      title="Monthly Engagement & Post Volume",
                      legend=dict(orientation="h", y=1.1))
    fig.update_yaxes(title_text="Engagement", secondary_y=False)
    fig.update_yaxes(title_text="Posts", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    topic_eng = (fdf.groupby("topic")["total_engagement"]
                 .mean().sort_values(ascending=True).tail(10))
    fig2 = px.bar(x=topic_eng.values, y=topic_eng.index,
                  orientation="h", color=topic_eng.values,
                  color_continuous_scale="Viridis",
                  title="Avg Engagement by Topic",
                  labels={"x":"Avg Engagement","y":"Topic"},
                  template=CHART_TEMPLATE, height=320)
    fig2.update_layout(coloraxis_showscale=False, showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

# ── Row 2: Viral Score + Content Type ─────────────────────────────────────────
st.markdown('<div class="section-header">⚡ Virality Analysis</div>', unsafe_allow_html=True)
col3, col4, col5 = st.columns(3)

with col3:
    fig3 = px.histogram(fdf, x="viral_score", nbins=30,
                        color_discrete_sequence=[COLOURS["primary"]],
                        title="Viral Score Distribution",
                        template=CHART_TEMPLATE, height=280)
    fig3.update_layout(bargap=0.05)
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    ct_viral = fdf.groupby("content_type")["viral_score"].mean().reset_index()
    fig4 = px.bar(ct_viral, x="content_type", y="viral_score",
                  color="viral_score", color_continuous_scale="Plasma",
                  title="Avg Viral Score by Content Type",
                  template=CHART_TEMPLATE, height=280)
    fig4.update_layout(coloraxis_showscale=False, xaxis_tickangle=-15)
    st.plotly_chart(fig4, use_container_width=True)

with col5:
    topic_viral = fdf.groupby("topic")["viral_score"].mean().nlargest(8).reset_index()
    fig5 = px.pie(topic_viral, values="viral_score", names="topic",
                  title="Viral Score Share by Topic",
                  color_discrete_sequence=px.colors.qualitative.Vivid,
                  template=CHART_TEMPLATE, height=280)
    fig5.update_traces(textposition="inside", textinfo="label+percent")
    st.plotly_chart(fig5, use_container_width=True)

# ── Row 3: Engagement Heatmap ─────────────────────────────────────────────────
st.markdown('<div class="section-header">🗓 Engagement Heatmap</div>', unsafe_allow_html=True)
col6, col7 = st.columns([3, 2])

with col6:
    pivot = fdf.pivot_table(
        values="total_engagement", index="content_type",
        columns="hour", aggfunc="mean"
    ).round(0)
    fig6 = px.imshow(pivot, color_continuous_scale="Viridis",
                     title="Avg Engagement: Content Type × Posting Hour",
                     template=CHART_TEMPLATE, height=300,
                     labels=dict(x="Hour of Day", y="Content Type", color="Avg Engagement"))
    st.plotly_chart(fig6, use_container_width=True)

with col7:
    hour_eng = fdf.groupby("hour")["total_engagement"].mean().reset_index()
    fig7 = px.area(hour_eng, x="hour", y="total_engagement",
                   title="Best Posting Hours",
                   color_discrete_sequence=[COLOURS["accent"]],
                   template=CHART_TEMPLATE, height=300)
    fig7.add_vrect(x0=6, x1=11, fillcolor="green", opacity=0.1, annotation_text="Morning")
    fig7.add_vrect(x0=17, x1=22, fillcolor="purple", opacity=0.1, annotation_text="Evening")
    st.plotly_chart(fig7, use_container_width=True)

# ── Row 4: Sentiment ──────────────────────────────────────────────────────────
st.markdown('<div class="section-header">💬 Sentiment Analysis</div>', unsafe_allow_html=True)
col8, col9, col10 = st.columns(3)

with col8:
    sent_counts = cdf["sentiment"].value_counts().reset_index()
    sent_counts.columns = ["sentiment","count"]
    colour_map = {"Positive": COLOURS["success"],
                  "Neutral":  COLOURS["warning"],
                  "Negative": COLOURS["secondary"]}
    fig8 = px.pie(sent_counts, values="count", names="sentiment",
                  title="Overall Sentiment Distribution",
                  color="sentiment", color_discrete_map=colour_map,
                  template=CHART_TEMPLATE, height=280, hole=0.4)
    st.plotly_chart(fig8, use_container_width=True)

with col9:
    merged = cdf.merge(df[["post_id","topic"]], on="post_id", how="left")
    topic_sent = (merged.groupby(["topic","sentiment"])
                  .size().reset_index(name="count"))
    topic_top  = merged["topic"].value_counts().head(8).index
    topic_sent = topic_sent[topic_sent["topic"].isin(topic_top)]
    fig9 = px.bar(topic_sent, x="count", y="topic", color="sentiment",
                  color_discrete_map=colour_map,
                  title="Topic-Wise Sentiment",
                  template=CHART_TEMPLATE, height=280,
                  orientation="h", barmode="stack")
    st.plotly_chart(fig9, use_container_width=True)

with col10:
    sent_time = merged.merge(df[["post_id","month"]], on="post_id", how="left")
    sent_monthly = (sent_time.groupby(["month","sentiment"])
                    .size().reset_index(name="count")
                    .sort_values("month"))
    fig10 = px.line(sent_monthly, x="month", y="count", color="sentiment",
                    color_discrete_map=colour_map,
                    title="Sentiment Trend Over Time",
                    template=CHART_TEMPLATE, height=280)
    fig10.update_xaxes(tickangle=45)
    st.plotly_chart(fig10, use_container_width=True)

# ── Row 5: Save-to-Share + Scatter ───────────────────────────────────────────
st.markdown('<div class="section-header">🔍 Deep Dive Analytics</div>', unsafe_allow_html=True)
col11, col12 = st.columns(2)

with col11:
    s2s = fdf.groupby("topic")["save_to_share"].mean().sort_values(ascending=False).reset_index()
    fig11 = px.bar(s2s, x="save_to_share", y="topic", orientation="h",
                   color="save_to_share", color_continuous_scale="Turbo",
                   title="Save-to-Share Ratio by Topic (Resonance Metric)",
                   template=CHART_TEMPLATE, height=320)
    fig11.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig11, use_container_width=True)

with col12:
    sample = fdf.sample(min(500, len(fdf)), random_state=42)
    fig12 = px.scatter(sample, x="shares", y="saves",
                       color="viral_score", size="total_engagement",
                       hover_data=["topic","content_type"],
                       color_continuous_scale="Plasma",
                       title="Shares vs Saves (sized by Engagement, coloured by Viral Score)",
                       template=CHART_TEMPLATE, height=320)
    st.plotly_chart(fig12, use_container_width=True)

# ── Row 6: Top Posts Table ─────────────────────────────────────────────────────
st.markdown('<div class="section-header">🏆 Top Performing Posts</div>', unsafe_allow_html=True)
top_posts = (fdf.nlargest(15, "viral_score")
             [["post_id","topic","content_type","viral_score","total_engagement",
               "shares","saves","retention_rate"]]
             .reset_index(drop=True))
top_posts.index += 1
st.dataframe(top_posts.style.background_gradient(subset=["viral_score"], cmap="Purples"),
             use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;margin-top:40px;padding:16px;
            color:#4a5568;font-size:0.8rem;border-top:1px solid #2d3447;">
  Data-Driven Social Engagement Initiative · Built with Streamlit + Plotly
</div>
""", unsafe_allow_html=True)
