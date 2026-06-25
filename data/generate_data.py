import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

topics = ["Social Anxiety","Dating","Mental Health","Career Stress","Friendship","Self-Worth",
          "Loneliness","Productivity","Body Image","Toxic Relationships","Growth Mindset",
          "Morning Routines","Burnout","Imposter Syndrome","Digital Detox"]
content_types = ["Short Video","Long Video","Carousel","Story","Reel"]
posting_times = ["06:00","07:00","08:00","09:00","12:00","13:00","17:00","18:00","19:00","20:00","21:00","22:00"]

rows = []
start_date = datetime(2024, 1, 1)
for i in range(1, 1001):
    topic = random.choice(topics)
    ctype = random.choice(content_types)
    base = random.randint(500, 50000)
    likes    = int(base * random.uniform(0.3, 1.0))
    shares   = int(base * random.uniform(0.05, 0.4))
    saves    = int(base * random.uniform(0.04, 0.35))
    comments = int(base * random.uniform(0.02, 0.15))
    retention= round(random.uniform(20, 95), 2)
    reach    = int(base * random.uniform(1.0, 5.0))
    impressions = int(reach * random.uniform(1.1, 2.5))
    ptime    = random.choice(posting_times)
    date     = (start_date + timedelta(days=random.randint(0,540))).strftime("%Y-%m-%d")
    rows.append([f"POST{i:04d}", topic, ctype, likes, shares, saves,
                 comments, retention, reach, impressions, ptime, date])

df = pd.DataFrame(rows, columns=["post_id","topic","content_type","likes","shares","saves",
                                  "comments","retention_rate","reach","impressions","posting_time","date"])
df.to_csv("/home/claude/DataDrivenSocialEngagement/data/posts.csv", index=False)
print(f"posts.csv: {len(df)} rows")

sentiments = ["Positive","Neutral","Negative"]
positive_comments = [
    "This is exactly what I needed to hear today!","I felt so seen watching this!",
    "You just described my entire life omg","This hit different sharing immediately",
    "Thank you for making this I cried","Saving this forever","100 percent relatable",
    "I needed this reminder so badly","Best content I have seen all week",
    "This explains everything I have been feeling","You get it you really get it",
    "Sending this to my therapist lol","Screenshotted this for my bad days",
    "I thought I was the only one","This changed my perspective completely",
    "Absolutely needed this today","My entire friend group can relate",
    "Shared this five times already","This creator understands the struggle",
    "Finally someone said it out loud"]
neutral_comments = [
    "Interesting take on this","Never thought about it this way","Makes sense I guess",
    "Good points overall","I have mixed feelings about this","Somewhat relatable",
    "Decent content","Not sure if I fully agree","Could be more detailed",
    "Average video for this topic","It is okay I suppose","Nothing new but well made",
    "I have seen similar content before","Fairly informative","Watchable",
    "Has some good moments","Worth one watch","Okay for a quick overview",
    "Gets the point across","Middle of the road"]
negative_comments = [
    "This is not relatable at all","I disagree with most of this","Waste of my time",
    "Oversimplified and shallow","Not accurate in my experience","Too generic",
    "Did not connect with this at all","Missing the point entirely","Boring",
    "Could not finish watching","Not helpful","Too dramatic","Misleading content",
    "Expected better from this creator","Did not enjoy this one",
    "Felt very surface level","No new information here","Skipped halfway through",
    "Not for everyone","Disappointed with this one"]

comment_rows = []
post_ids = [f"POST{i:04d}" for i in range(1, 1001)]
for j in range(1, 5001):
    pid  = random.choice(post_ids)
    sent = random.choices(sentiments, weights=[0.55, 0.25, 0.20])[0]
    pool = positive_comments if sent=="Positive" else (neutral_comments if sent=="Neutral" else negative_comments)
    txt  = random.choice(pool)
    comment_rows.append([f"CMT{j:05d}", pid, txt, sent])

cdf = pd.DataFrame(comment_rows, columns=["comment_id","post_id","comment_text","sentiment"])
cdf.to_csv("/home/claude/DataDrivenSocialEngagement/data/comments.csv", index=False)
print(f"comments.csv: {len(cdf)} rows")
