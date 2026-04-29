import re
import random
import math
from datetime import datetime, timedelta
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns

# Make all charts look clean and consistent
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#F8F9FA",
    "axes.grid":        True,
    "grid.color":       "#DDDDDD",
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})
random.seed(42)          # reproducibility


# SECTION 1 – DATASET GENERATION

def generate_dataset(n: int = 400) -> pd.DataFrame:
    """
    Generate a realistic synthetic dataset of social media posts.

    Parameters
    ----------
    n : int
        Number of posts to generate (default 400).

    Returns
    -------
    pd.DataFrame with columns:
        post_id, username, platform, category, post_text,
        timestamp, likes, retweets, comments
    """

    # --- Template pools -------------------------------------------------------
    positive_templates = [
        "Absolutely love {product}! Best purchase I've made all year. Highly recommend!",
        "{product} exceeded all my expectations. The quality is outstanding!",
        "Just got my {product} and I'm blown away. {brand} really delivered.",
        "Five stars for {product}. Customer service was also top-notch!",
        "Incredible experience with {brand}. Will definitely buy again.",
        "The new {product} is a game-changer. So happy with this purchase!",
        "Honestly impressed by {brand}'s commitment to quality. {product} is flawless.",
        "Can't stop recommending {product} to everyone I know. Totally worth it!",
        "Great value for money! {product} from {brand} is simply the best.",
        "Fast delivery, perfect packaging, and an amazing {product}. Thank you {brand}!",
        "My life changed after getting {product}. No exaggeration!",
        "Thrilled with {product}! The features are exactly what I needed.",
        "Amazing customer support from {brand} when setting up {product}.",
        "Loved every bit of using {product}. Will be a loyal customer forever.",
        "So smooth, so fast, so reliable – {product} is unbeatable.",
    ]

    negative_templates = [
        "Deeply disappointed with {product}. Stopped working within a week.",
        "{brand} has the worst customer service I've ever experienced. Avoid {product}!",
        "Complete waste of money. {product} is nothing like what was advertised.",
        "Terrible quality! My {product} broke in just 3 days. Very frustrated.",
        "Never buying from {brand} again. {product} was a total letdown.",
        "The {product} I received was damaged and {brand} refused to replace it.",
        "Extremely poor experience. {product} doesn't even function properly.",
        "Shipping took 3 weeks and {product} arrived broken. Unacceptable!",
        "{brand} ignored my complaint about a defective {product}. Shocking!",
        "Buyer beware! {product} looks nothing like the photos. False advertising!",
        "Regret buying {product}. The quality is shockingly poor for the price.",
        "Awful! {brand} charged me twice and {product} never arrived.",
        "{product} overheated in minutes. Dangerous product from {brand}!",
        "Returns process for {brand} is a nightmare. Stuck with a broken {product}.",
        "Hidden charges and terrible {product} quality. {brand} is a scam!",
    ]

    neutral_templates = [
        "Just unboxed my {product}. Will share my full review after using it.",
        "Received {product} from {brand} today. Setup was straightforward.",
        "{brand} released the new {product}. Interesting specs on paper.",
        "Comparing {product} with similar items before making a decision.",
        "Anyone else tried the latest {product}? Looking for honest opinions.",
        "Ordered {product} last week. Tracking shows it's out for delivery.",
        "{brand} announced an update to {product}. Changes seem moderate.",
        "The {product} has some good points and some not-so-good ones.",
        "Mixed feelings about {product}. Does the job but nothing special.",
        "Neutral review: {product} is average. Neither impressed nor disappointed.",
        "Using {product} for the first time. More thoughts coming soon.",
        "{brand} has a sale on {product}. Worth checking if you need one.",
        "The packaging of {product} was decent. Product itself is standard.",
        "So-so experience with {brand}. {product} is okay for the price.",
        "My {product} works fine but the instructions were a bit confusing.",
    ]

    products = [
        ("SmartPhone X12", "TechNova"), ("AirPods Pro", "SoundWave"),
        ("Laptop Z5", "CompuMax"),     ("Smart Watch V3", "TimeTech"),
        ("Coffee Maker Elite", "BrewCo"), ("Gaming Mouse", "PixelGear"),
        ("Fitness Tracker", "FitPlus"), ("Wireless Earbuds", "AudioMax"),
        ("Blender Pro", "KitchenAce"), ("Smart TV 55\"", "ViewTech"),
        ("Mechanical Keyboard", "TypeFast"), ("Portable Charger", "PowerBox"),
        ("Security Camera", "SafeHome"), ("Robot Vacuum", "CleanBot"),
        ("Air Purifier", "FreshAir"),
    ]

    platforms   = ["Twitter", "Instagram", "Facebook", "Reddit", "LinkedIn"]
    categories  = ["Electronics", "Appliances", "Accessories", "Software", "Services"]

    # usernames
    usernames = [
        f"user_{i:04d}" for i in range(1, 201)
    ] + [
        f"{name}_{random.randint(1, 999)}"
        for name in ["tech_fan", "gadget_guru", "honest_review", "daily_shopper",
                     "consumer_voice", "real_opinion", "buyer_beware", "happy_customer"]
        for _ in range(25)
    ]

    # Build base date range (past 90 days)
    base_date = datetime(2024, 10, 1)

    records = []
    for i in range(1, n + 1):
        product, brand = random.choice(products)
        sentiment_label = random.choices(
            ["positive", "negative", "neutral"],
            weights=[0.45, 0.30, 0.25]       
        )[0]

        if sentiment_label == "positive":
            tmpl = random.choice(positive_templates)
        elif sentiment_label == "negative":
            tmpl = random.choice(negative_templates)
        else:
            tmpl = random.choice(neutral_templates)

        post_text = tmpl.format(product=product, brand=brand)


        if random.random() < 0.3:
            extras = random.choice([
                f" #Review #{brand.replace(' ','')}",
                " 😊 #Happy",
                " 😤 #Frustrated",
                " 🔥 #MustHave",
                " 👎 #Disappointed",
                " #UnboxingDay",
            ])
            post_text += extras

        days_offset   = random.randint(0, 89)
        hour          = random.randint(7, 23)
        timestamp     = base_date + timedelta(days=days_offset, hours=hour,
                                              minutes=random.randint(0, 59))

        likes     = random.randint(0,  500) if sentiment_label == "positive"  else \
                    random.randint(0,  200) if sentiment_label == "negative"  else \
                    random.randint(0,  100)
        retweets  = random.randint(0,  likes // 5 + 1)
        comments  = random.randint(0,  likes // 8 + 1)

        records.append({
            "post_id"         : i,
            "username"        : random.choice(usernames),
            "platform"        : random.choice(platforms),
            "category"        : random.choice(categories),
            "product"         : product,
            "brand"           : brand,
            "post_text"       : post_text,
            "timestamp"       : timestamp,
            "likes"           : likes,
            "retweets"        : retweets,
            "comments"        : comments,
            "actual_sentiment": sentiment_label,   # ground truth for validation
        })

    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    return df


# SECTION 2 – SENTIMENT ANALYSIS ENGINE

# Positive and negative opinion lexicons
POSITIVE_WORDS = {
    "love": 3.0, "excellent": 3.0, "outstanding": 3.0, "amazing": 3.0,
    "fantastic": 2.8, "incredible": 2.8, "best": 2.5, "wonderful": 2.5,
    "awesome": 2.5, "brilliant": 2.5, "perfect": 2.5, "great": 2.2,
    "superb": 2.2, "recommend": 2.0, "impressed": 2.0, "happy": 2.0,
    "pleased": 1.8, "satisfied": 1.8, "good": 1.5, "nice": 1.5,
    "smooth": 1.5, "fast": 1.3, "reliable": 1.5, "quality": 1.3,
    "delivered": 1.2, "top-notch": 2.5, "flawless": 2.5, "thrilled": 2.5,
    "unbeatable": 2.8, "game-changer": 2.8, "worth": 1.5, "easy": 1.3,
    "five": 1.5, "stars": 1.2, "loyal": 1.5, "enjoy": 1.5, "loved": 2.0,
}

NEGATIVE_WORDS = {
    "terrible": 3.0, "awful": 3.0, "horrible": 3.0, "worst": 3.0,
    "disgusting": 3.0, "scam": 3.0, "dangerous": 3.0, "broken": 2.5,
    "defective": 2.5, "disappointed": 2.5, "disappointment": 2.5,
    "useless": 2.5, "waste": 2.5, "frustrated": 2.2, "frustrating": 2.2,
    "avoid": 2.2, "regret": 2.2, "poor": 2.0, "bad": 2.0,
    "damaged": 2.0, "wrong": 1.8, "refused": 1.8, "ignored": 1.8,
    "charged": 1.5, "overheated": 2.5, "beware": 2.5, "nightmare": 2.8,
    "false": 2.0, "letdown": 2.5, "shocking": 2.0, "unacceptable": 2.5,
    "cheap": 1.5, "late": 1.3, "slow": 1.3, "never": 1.0,
}

NEGATION_WORDS = {"not", "no", "never", "neither", "nor", "cannot", "can't",
                  "won't", "wouldn't", "isn't", "aren't", "wasn't", "weren't",
                  "doesn't", "didn't", "don't", "hardly", "barely", "nothing"}

INTENSIFIERS = {"very": 1.3, "extremely": 1.5, "absolutely": 1.4, "totally": 1.3,
                "incredibly": 1.5, "really": 1.2, "so": 1.2, "super": 1.3,
                "completely": 1.3, "deeply": 1.3, "highly": 1.3}


def tokenise(text: str) -> list:
    """Lowercase and split text into word tokens."""
    return re.findall(r"[a-z'-]+", text.lower())


def compute_sentiment_score(text: str) -> float:
    """
    Compute a compound sentiment score in the range [-1.0, +1.0].

    Algorithm:
    - Scan each token against positive/negative lexicons.
    - Apply negation (flip score sign) within a 3-word window.
    - Apply intensifier (multiply score) if the previous token is an intensifier.
    - Normalise final sum to [-1, +1] using tanh.

    Returns
    -------
    float : compound score (-1 = very negative, 0 = neutral, +1 = very positive)
    """
    tokens = tokenise(text)
    raw_score = 0.0
    negation_window = 0         # tokens remaining under negation effect

    for idx, token in enumerate(tokens):
        if token in NEGATION_WORDS:
            negation_window = 3
            continue

        word_score = 0.0

        if token in POSITIVE_WORDS:
            word_score = POSITIVE_WORDS[token]
        elif token in NEGATIVE_WORDS:
            word_score = -NEGATIVE_WORDS[token]

        if word_score != 0.0:
            # Apply intensifier from previous token
            if idx > 0 and tokens[idx - 1] in INTENSIFIERS:
                word_score *= INTENSIFIERS[tokens[idx - 1]]

            # Apply negation
            if negation_window > 0:
                word_score *= -0.7      # partial flip (not a perfect opposite)

        raw_score += word_score

        if negation_window > 0:
            negation_window -= 1

    # Normalise with tanh so result is always in (-1, 1)
    return round(math.tanh(raw_score / 4), 4)


def classify_sentiment(score: float) -> str:
    """
    Map a compound score to a sentiment label.

    Thresholds (VADER convention):
        score >= +0.05  → Positive
        score <= -0.05  → Negative
        else            → Neutral
    """
    if score >= 0.05:
        return "positive"
    elif score <= -0.05:
        return "negative"
    else:
        return "neutral"


def run_sentiment_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply sentiment analysis to every post in the DataFrame.
    Adds columns: compound_score, predicted_sentiment, confidence.
    """
    print("[INFO] Running sentiment analysis on all posts...")
    df = df.copy()
    df["compound_score"]       = df["post_text"].apply(compute_sentiment_score)
    df["predicted_sentiment"]  = df["compound_score"].apply(classify_sentiment)
    df["confidence"]           = df["compound_score"].abs()   # 0-1 confidence proxy
    print(f"[INFO] Sentiment analysis complete. {len(df)} posts processed.\n")
    return df


# SECTION 3 – OPINION EXTRACTION

def extract_opinion_keywords(text: str) -> list:
    """
    Extract opinion-bearing words (adjectives, sentiment words) from a post.
    Returns a list of (word, polarity) tuples.
    """
    tokens    = tokenise(text)
    opinions  = []
    for tok in tokens:
        if tok in POSITIVE_WORDS:
            opinions.append((tok, "positive"))
        elif tok in NEGATIVE_WORDS:
            opinions.append((tok, "negative"))
    return opinions


def mine_opinions(df: pd.DataFrame) -> dict:
    """
    Aggregate opinion keywords across all posts.

    Returns
    -------
    dict with keys:
        top_positive_words : Counter
        top_negative_words : Counter
        per_product_opinion: dict  {product → {pos_count, neg_count}}
    """
    pos_counter = Counter()
    neg_counter = Counter()
    product_opinions = {}

    for _, row in df.iterrows():
        opinions = extract_opinion_keywords(row["post_text"])
        product  = row["product"]

        if product not in product_opinions:
            product_opinions[product] = {"positive": 0, "negative": 0}

        for word, polarity in opinions:
            if polarity == "positive":
                pos_counter[word]                     += 1
                product_opinions[product]["positive"] += 1
            else:
                neg_counter[word]                     += 1
                product_opinions[product]["negative"] += 1

    return {
        "top_positive_words" : pos_counter,
        "top_negative_words" : neg_counter,
        "per_product_opinion": product_opinions,
    }


# SECTION 4 – SUMMARY STATISTICS

def compute_summary_statistics(df: pd.DataFrame) -> dict:
    """
    Compute key summary statistics for the analytics report.
    """
    total        = len(df)
    pos_count    = (df["predicted_sentiment"] == "positive").sum()
    neg_count    = (df["predicted_sentiment"] == "negative").sum()
    neu_count    = (df["predicted_sentiment"] == "neutral").sum()

    avg_score    = df["compound_score"].mean()
    avg_likes    = df["likes"].mean()
    avg_rt       = df["retweets"].mean()

    # Platform breakdown
    platform_counts = df.groupby("platform")["predicted_sentiment"].value_counts().unstack(fill_value=0)

    # Engagement by sentiment
    eng_by_sent  = df.groupby("predicted_sentiment")[["likes", "retweets", "comments"]].mean().round(1)

    # Most discussed products
    product_counts = df["product"].value_counts().head(5)

    stats = {
        "total_posts"         : total,
        "positive_count"      : int(pos_count),
        "negative_count"      : int(neg_count),
        "neutral_count"       : int(neu_count),
        "positive_pct"        : round(pos_count / total * 100, 1),
        "negative_pct"        : round(neg_count / total * 100, 1),
        "neutral_pct"         : round(neu_count / total * 100, 1),
        "avg_compound_score"  : round(avg_score, 4),
        "avg_likes"           : round(avg_likes, 1),
        "avg_retweets"        : round(avg_rt, 1),
        "platform_breakdown"  : platform_counts,
        "engagement_by_sent"  : eng_by_sent,
        "top_products"        : product_counts,
    }

    return stats


def print_summary(stats: dict) -> None:
    """Pretty-print summary statistics to the console."""
    divider = "=" * 60
    print(divider)
    print("  SUMMARY STATISTICS – Social Media Sentiment Dashboard")
    print(divider)
    print(f"  Total Posts Analysed : {stats['total_posts']}")
    print(f"  Positive             : {stats['positive_count']} ({stats['positive_pct']}%)")
    print(f"  Negative             : {stats['negative_count']} ({stats['negative_pct']}%)")
    print(f"  Neutral              : {stats['neutral_count']}  ({stats['neutral_pct']}%)")
    print(f"  Avg Compound Score   : {stats['avg_compound_score']}")
    print(f"  Avg Likes / Post     : {stats['avg_likes']}")
    print(f"  Avg Retweets / Post  : {stats['avg_retweets']}")
    print(divider)
    print("\n  Engagement Metrics by Sentiment:")
    print(stats["engagement_by_sent"].to_string())
    print("\n  Top 5 Most-Discussed Products:")
    for prod, cnt in stats["top_products"].items():
        print(f"    {prod:<30} {cnt} posts")
    print(divider)



# SECTION 5 – MANUAL VALIDATION

def validate_sample(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """
    Validate predicted sentiment against ground-truth labels on a random sample.

    Prints a formatted comparison table and accuracy metric.

    Parameters
    ----------
    df : DataFrame with 'actual_sentiment' and 'predicted_sentiment' columns.
    n  : sample size (default 20).

    Returns
    -------
    pd.DataFrame – the validation sample.
    """
    sample = df.sample(n, random_state=7).copy()
    sample["match"] = sample["actual_sentiment"] == sample["predicted_sentiment"]
    accuracy = sample["match"].mean() * 100

    print("\n" + "=" * 60)
    print("  MANUAL VALIDATION – Sample of 20 Posts")
    print("=" * 60)
    print(f"  {'Post ID':<8} {'Actual':<12} {'Predicted':<12} {'Score':>8}  {'Match?'}")
    print(f"  {'-'*7:<8} {'-'*10:<12} {'-'*10:<12} {'-'*7:>8}  {'-'*6}")
    for _, row in sample.iterrows():
        mark = "✓" if row["match"] else "✗"
        print(f"  {row['post_id']:<8} {row['actual_sentiment']:<12} "
              f"{row['predicted_sentiment']:<12} {row['compound_score']:>8.4f}  {mark}")
    print(f"\n  Validation Accuracy on {n}-post Sample: {accuracy:.1f}%")
    print("=" * 60)

    return sample


# SECTION 6 – VISUALISATIONS

COLORS = {
    "positive": "#2ECC71",
    "negative": "#E74C3C",
    "neutral" : "#95A5A6",
}


def plot_sentiment_distribution(df: pd.DataFrame, ax=None) -> None:
    """Bar chart: overall sentiment category distribution."""
    counts = df["predicted_sentiment"].value_counts().reindex(
                ["positive", "negative", "neutral"], fill_value=0)
    colors = [COLORS[s] for s in counts.index]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    bars = ax.bar(counts.index, counts.values, color=colors, width=0.5, edgecolor="white")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(val), ha="center", va="bottom", fontweight="bold", fontsize=10)

    ax.set_title("Overall Sentiment Distribution", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Sentiment Category")
    ax.set_ylabel("Number of Posts")
    ax.set_ylim(0, counts.max() * 1.15)


def plot_sentiment_pie(df: pd.DataFrame, ax=None) -> None:
    """Pie chart: sentiment share as percentages."""
    counts = df["predicted_sentiment"].value_counts().reindex(
                ["positive", "negative", "neutral"], fill_value=0)

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))

    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        colors=[COLORS[s] for s in counts.index],
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.80,
        wedgeprops=dict(edgecolor="white", linewidth=2),
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight("bold")
    ax.set_title("Sentiment Share (%)", fontsize=13, fontweight="bold", pad=10)


def plot_sentiment_trend(df: pd.DataFrame, ax=None) -> None:
    """Line chart: daily count of each sentiment over time."""
    df2 = df.copy()
    df2["date"] = pd.to_datetime(df2["timestamp"]).dt.date

    daily = (df2.groupby(["date", "predicted_sentiment"])
                .size()
                .unstack(fill_value=0)
                .sort_index())

    # 7-day rolling average for smoother trend
    daily_smooth = daily.rolling(7, min_periods=1).mean()

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))

    for sentiment in ["positive", "negative", "neutral"]:
        if sentiment in daily_smooth.columns:
            ax.plot(daily_smooth.index, daily_smooth[sentiment],
                    label=sentiment.capitalize(), color=COLORS[sentiment],
                    linewidth=2.5, marker="o", markersize=3)

    ax.set_title("Sentiment Trend Over Time (7-day Rolling Average)",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Date")
    ax.set_ylabel("Post Count (smoothed)")
    ax.legend(loc="upper right", fontsize=9)
    ax.tick_params(axis="x", rotation=30)


def plot_platform_breakdown(df: pd.DataFrame, ax=None) -> None:
    """Stacked bar chart: sentiment mix per platform."""
    pf = (df.groupby(["platform", "predicted_sentiment"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=["positive", "negative", "neutral"], fill_value=0))

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    bottom = pd.Series([0] * len(pf), index=pf.index)
    for sentiment in ["positive", "negative", "neutral"]:
        ax.bar(pf.index, pf[sentiment], bottom=bottom,
               color=COLORS[sentiment], label=sentiment.capitalize(),
               edgecolor="white", linewidth=0.8)
        bottom += pf[sentiment]

    ax.set_title("Sentiment Distribution by Platform", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Platform")
    ax.set_ylabel("Post Count")
    ax.legend(loc="upper right", fontsize=9)
    ax.tick_params(axis="x", rotation=15)


def plot_score_histogram(df: pd.DataFrame, ax=None) -> None:
    """Histogram of compound sentiment scores."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    ax.hist(df["compound_score"], bins=30, color="#5D6D7E", edgecolor="white", alpha=0.85)
    ax.axvline(0.05, color=COLORS["positive"], linestyle="--", linewidth=1.5, label="Positive threshold")
    ax.axvline(-0.05, color=COLORS["negative"], linestyle="--", linewidth=1.5, label="Negative threshold")
    ax.axvline(df["compound_score"].mean(), color="#F39C12", linewidth=2, linestyle="-",
               label=f"Mean ({df['compound_score'].mean():.3f})")

    ax.set_title("Distribution of Compound Sentiment Scores",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Compound Score")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)


def plot_top_opinion_words(opinions: dict, ax_pos=None, ax_neg=None) -> None:
    """Horizontal bar charts: top 10 positive and negative opinion words."""
    top_pos = opinions["top_positive_words"].most_common(10)
    top_neg = opinions["top_negative_words"].most_common(10)

    def _hbar(ax, items, color, title):
        if not items:
            return
        words, counts = zip(*items)
        ax.barh(words[::-1], counts[::-1], color=color, edgecolor="white")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Frequency")
        for i, v in enumerate(counts[::-1]):
            ax.text(v + 0.3, i, str(v), va="center", fontsize=8)

    if ax_pos is None:
        fig, (ax_pos, ax_neg) = plt.subplots(1, 2, figsize=(12, 4))
    _hbar(ax_pos, top_pos, COLORS["positive"], "Top 10 Positive Opinion Words")
    _hbar(ax_neg, top_neg, COLORS["negative"], "Top 10 Negative Opinion Words")


def plot_engagement_by_sentiment(df: pd.DataFrame, ax=None) -> None:
    """Grouped bar chart: avg likes/retweets/comments by sentiment."""
    eng = df.groupby("predicted_sentiment")[["likes", "retweets", "comments"]].mean()
    eng = eng.reindex(["positive", "negative", "neutral"])

    x    = range(len(eng))
    w    = 0.25
    metrics = ["likes", "retweets", "comments"]
    palette = ["#3498DB", "#E67E22", "#9B59B6"]

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))

    for i, (metric, color) in enumerate(zip(metrics, palette)):
        offset = [xi + (i - 1) * w for xi in x]
        ax.bar(offset, eng[metric], width=w, label=metric.capitalize(),
               color=color, edgecolor="white")

    ax.set_xticks(list(x))
    ax.set_xticklabels(["Positive", "Negative", "Neutral"])
    ax.set_title("Avg Engagement Metrics by Sentiment",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("Average Count")
    ax.legend(fontsize=9)


def plot_product_sentiment(opinions: dict, ax=None) -> None:
    """Horizontal stacked bar: positive vs negative opinion counts per product."""
    prod_op = opinions["per_product_opinion"]
    products = list(prod_op.keys())
    pos_vals = [prod_op[p]["positive"] for p in products]
    neg_vals = [prod_op[p]["negative"] for p in products]

    # Sort by total mentions
    combined = sorted(zip(products, pos_vals, neg_vals),
                      key=lambda x: x[1] + x[2], reverse=True)[:10]
    products, pos_vals, neg_vals = zip(*combined)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    y = range(len(products))
    ax.barh(y, pos_vals, color=COLORS["positive"], label="Positive", edgecolor="white")
    ax.barh(y, [-v for v in neg_vals], color=COLORS["negative"], label="Negative", edgecolor="white")
    ax.set_yticks(list(y))
    ax.set_yticklabels(products, fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Opinion Word Frequency")
    ax.set_title("Product-Level Opinion Mining (Top 10 Products)",
                 fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=9)


# SECTION 7 – MAIN DASHBOARD  (All charts in one figure)

def build_dashboard(df: pd.DataFrame, opinions: dict, stats: dict) -> None:
    """
    Compile all visualisations into a single dashboard figure.
    Saves to 'smt_module6_dashboard.png'.
    """
    fig = plt.figure(figsize=(20, 24))
    fig.suptitle(
        "IHC – SMT Module 6: Social Media Analytics & Sentiment Analysis Dashboard\n"
        "Dataset: 400 Synthetic Social Media Posts | Tool: Python (Custom VADER-Style Engine)",
        fontsize=15, fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Row 1 – Distribution, Pie, Trend
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Row 2 – Platform, Score histogram, Engagement
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    # Row 3 – Opinion words (pos + neg)
    ax7 = fig.add_subplot(gs[2, 0])
    ax8 = fig.add_subplot(gs[2, 1])

    # Row 3 (right) + Row 4 – Product opinion + trend (full width)
    ax9  = fig.add_subplot(gs[2, 2])
    ax10 = fig.add_subplot(gs[3, :])

    # Fill each subplot
    plot_sentiment_distribution(df, ax=ax1)
    plot_sentiment_pie(df, ax=ax2)
    plot_score_histogram(df, ax=ax3)

    plot_platform_breakdown(df, ax=ax4)
    plot_engagement_by_sentiment(df, ax=ax5)
    plot_product_sentiment(opinions, ax=ax9)

    # Score by category (boxplot)
    df["predicted_sentiment_cap"] = df["predicted_sentiment"].str.capitalize()
    sns.boxplot(
        data=df, x="predicted_sentiment_cap", y="compound_score",
        palette={"Positive": COLORS["positive"],
                 "Negative": COLORS["negative"],
                 "Neutral" : COLORS["neutral"]},
        ax=ax6, order=["Positive", "Negative", "Neutral"]
    )
    ax6.set_title("Score Distribution per Sentiment Class",
                  fontsize=13, fontweight="bold", pad=10)
    ax6.set_xlabel("Sentiment")
    ax6.set_ylabel("Compound Score")

    plot_top_opinion_words(opinions, ax_pos=ax7, ax_neg=ax8)

    # Full-width trend at bottom
    plot_sentiment_trend(df, ax=ax10)

    out_path = "smt_module6_dashboard.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n[INFO] Dashboard saved → {out_path}")
    plt.close()



# SECTION 8 – SAVE DATASET & RESULTS

def save_outputs(df: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Save full results and validation sample to CSV."""
    full_path   = "smt_posts_with_sentiment.csv"
    sample_path = "smt_validation_sample.csv"

    cols_to_save = ["post_id", "username", "platform", "category", "product",
                    "brand", "post_text", "timestamp", "likes", "retweets",
                    "comments", "compound_score", "predicted_sentiment",
                    "actual_sentiment"]

    df[cols_to_save].to_csv(full_path, index=False)
    sample[cols_to_save + ["match"]].to_csv(sample_path, index=False)

    print(f"[INFO] Full results CSV saved  → {full_path}")
    print(f"[INFO] Validation sample saved → {sample_path}")


# SECTION 9 – GENERATE KEY INSIGHTS REPORT  (text)

def print_insights(df: pd.DataFrame, stats: dict, opinions: dict) -> None:
    """Print 10 key analytical insights derived from the data."""
    divider = "─" * 60
    print(f"\n{divider}")
    print("  KEY INSIGHTS FROM SENTIMENT ANALYSIS")
    print(divider)

    # 1. Overall sentiment tone
    dominant = max(["positive", "negative", "neutral"],
                   key=lambda s: stats[f"{s}_count"])
    print(f"  1. The dataset is predominantly {dominant.upper()} "
          f"({stats[f'{dominant}_pct']}% of posts).")

    # 2. Average compound score
    score = stats["avg_compound_score"]
    tone  = "slightly positive" if score > 0 else "slightly negative" if score < 0 else "neutral"
    print(f"  2. The average compound sentiment score is {score} ({tone} overall tone).")

    # 3. Most engaging sentiment
    eng    = stats["engagement_by_sent"]["likes"]
    top_s  = eng.idxmax()
    print(f"  3. {top_s.capitalize()} posts receive the highest average engagement "
          f"({eng[top_s]:.0f} avg likes).")

    # 4. Most-discussed product
    top_prod = stats["top_products"].index[0]
    top_cnt  = stats["top_products"].iloc[0]
    print(f"  4. '{top_prod}' is the most-discussed product with {top_cnt} posts.")

    # 5. Most-used positive word
    top_pos_word = opinions["top_positive_words"].most_common(1)[0]
    print(f"  5. Most frequent positive opinion word: '{top_pos_word[0]}' "
          f"(used {top_pos_word[1]} times).")

    # 6. Most-used negative word
    top_neg_word = opinions["top_negative_words"].most_common(1)[0]
    print(f"  6. Most frequent negative opinion word: '{top_neg_word[0]}' "
          f"(used {top_neg_word[1]} times).")

    # 7. Platform with highest negative ratio
    platform_neg = (df[df["predicted_sentiment"] == "negative"]
                    .groupby("platform").size() /
                    df.groupby("platform").size()).sort_values(ascending=False)
    worst_pf = platform_neg.index[0]
    print(f"  7. {worst_pf} has the highest negative sentiment ratio "
          f"({platform_neg.iloc[0]*100:.1f}%).")

    # 8. Best rated product (avg compound score)
    prod_score = df.groupby("product")["compound_score"].mean().sort_values(ascending=False)
    best_prod  = prod_score.index[0]
    print(f"  8. '{best_prod}' has the highest avg sentiment score "
          f"({prod_score.iloc[0]:.3f}).")

    # 9. Worst rated product
    worst_prod = prod_score.index[-1]
    print(f"  9. '{worst_prod}' has the lowest avg sentiment score "
          f"({prod_score.iloc[-1]:.3f}) – needs attention.")

    # 10. Peak negative period
    df2 = df.copy()
    df2["week"] = pd.to_datetime(df2["timestamp"]).dt.isocalendar().week
    neg_by_week = (df2[df2["predicted_sentiment"] == "negative"]
                   .groupby("week").size().sort_values(ascending=False))
    peak_week = neg_by_week.index[0] if len(neg_by_week) > 0 else "N/A"
    print(f"  10. Negative posts peaked in calendar week {peak_week}. "
          f"Recommend investigating events during this period.")

    print(divider)



# MAIN ENTRY POINT


def main():
    print("=" * 60)
    print("  SMT Module 6 – Social Media Sentiment Dashboard")
    print("=" * 60)

    # Step 1 – Generate dataset
    print("\n[STEP 1] Generating synthetic dataset of 400 posts...")
    df = generate_dataset(n=400)
    print(f"[INFO] Dataset created: {df.shape[0]} rows × {df.shape[1]} columns")
    print(df[["post_id", "platform", "product", "post_text"]].head(3).to_string(index=False))

    # Step 2 – Sentiment analysis
    print("\n[STEP 2] Running sentiment analysis...")
    df = run_sentiment_analysis(df)

    # Step 3 – Opinion mining
    print("[STEP 3] Mining opinion keywords...")
    opinions = mine_opinions(df)

    # Step 4 – Summary statistics
    print("[STEP 4] Computing summary statistics...")
    stats = compute_summary_statistics(df)
    print_summary(stats)

    # Step 5 – Manual validation
    print("[STEP 5] Validating on 20-post sample...")
    validation_sample = validate_sample(df, n=20)

    # Step 6 – Key insights
    print("[STEP 6] Generating key insights...")
    print_insights(df, stats, opinions)

    # Step 7 – Build visualisation dashboard
    print("\n[STEP 7] Building visualisation dashboard...")
    build_dashboard(df, opinions, stats)

    # Step 8 – Save output files
    print("\n[STEP 8] Saving output files...")
    save_outputs(df, validation_sample)

    print("\n[DONE] All outputs generated successfully!")
    print("  Files saved to /mnt/user-data/outputs/")
    print("  ✓ smt_module6_dashboard.png")
    print("  ✓ smt_posts_with_sentiment.csv")
    print("  ✓ smt_validation_sample.csv")


if __name__ == "__main__":
    main()
