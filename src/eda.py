import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocess import TARGET, ID_COL, build_features

os.makedirs("figures", exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figures/{name}", dpi=150)
    plt.close(fig)
    print(f"  saved figures/{name}")


def present(df, cols):
    return [c for c in cols if c in df.columns]


# class balance
def class_balance(df):
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(["Red wins", "Blue wins"], counts.values, color=["#d1495b", "#00798c"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v} ({v / len(df):.1%})", ha="center", va="bottom")
    ax.set_ylabel("Games")
    ax.set_title("Class balance")
    save(fig, "01_class_balance.png")


# distributions of key features
def histograms(df):
    cols = present(df, ["blueGoldDiff", "blueExperienceDiff", "blueKills", "blueTotalGold"])
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.5))
    for ax, c in zip(np.atleast_1d(axes), cols):
        ax.hist(df[c], bins=40, color="#00798c", edgecolor="white")
        ax.set_title(c)
    save(fig, "02_histograms.png")


# key features split by match outcome
def boxplots(df):
    cols = present(df, ["blueGoldDiff", "blueExperienceDiff", "blueKills"])
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4))
    for ax, c in zip(np.atleast_1d(axes), cols):
        ax.boxplot([df.loc[df[TARGET] == k, c] for k in (0, 1)], patch_artist=True)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Red won", "Blue won"])
        ax.set_title(c)
    save(fig, "03_boxplots_by_outcome.png")


# blue win rate by objective counts
def winrates(df):
    cols = present(df, ["blueFirstBlood", "blueDragons", "blueHeralds", "blueTowersDestroyed"])
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.5))
    for ax, c in zip(np.atleast_1d(axes), cols):
        g = df.groupby(c)[TARGET].agg(["mean", "size"])
        g = g[g["size"] >= 30]
        ax.bar(g.index.astype(str), g["mean"], color="#edae49")
        ax.axhline(0.5, color="grey", linestyle="--")
        ax.set_ylim(0, 1)
        ax.set_xlabel(c)
        ax.set_ylabel("Blue win rate")
    save(fig, "04_winrate_by_feature.png")


# correlation heatmap of engineered features
def correlation(df):
    X = build_features(df.drop(columns=[c for c in (ID_COL, TARGET) if c in df.columns]))
    X[TARGET] = df[TARGET].values
    corr = X.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "05_correlation_heatmap.png")
    print("\nStrongest correlations with blueWins:")
    print(corr[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False).head(8).round(3).to_string())


# raw columns that are near-duplicates of each other
def redundancy(df, threshold=0.99):
    num = df.drop(columns=[c for c in (ID_COL, TARGET) if c in df.columns]).select_dtypes("number")
    corr, cols = num.corr(), list(num.columns)
    print(f"\nRaw column pairs with |correlation| > {threshold}:")
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if abs(corr.loc[a, b]) > threshold:
                print(f"  {a:30s} {b:30s} {corr.loc[a, b]:+.4f}")


if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/high_diamond_ranked_10min.csv")
    print(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns")
    df.describe().T.to_csv("figures/summary_statistics.csv")
    class_balance(df)
    histograms(df)
    boxplots(df)
    winrates(df)
    correlation(df)
    redundancy(df)
