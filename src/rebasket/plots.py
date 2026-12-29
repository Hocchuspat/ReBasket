"""Графики и таблица для README."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .data import POSITION_KEY
from .repeat import customer_stats, mark_repeats, summarize


def plot_repeat_rates(stats: pd.DataFrame, period: str) -> Figure:
    """Распределение по клиентам и две оценки среднего на одной шкале."""
    summary = summarize(stats)
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=110)
    ax.hist(stats["repeat_rate"], bins=20, range=(0, 100), rwidth=0.93, color="#399095")

    markers = [
        ("median_pct", "Медиана", "#182E54", "-"),
        ("customer_mean_pct", "Среднее по клиентам", "#C64B16", "--"),
        ("item_weighted_pct", "Доля по всем позициям", "#7046A0", ":"),
    ]
    for key, name, color, style in markers:
        value = summary[key]
        ax.axvline(
            value,
            linewidth=2.6,
            color=color,
            linestyle=style,
            label=f"{name}   {value:.2f}%".replace(".", ","),
        )

    ax.legend(
        loc="upper right",
        fontsize=10.5,
        handlelength=2.6,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
        labelspacing=0.8,
    )
    ax.set_title(
        "Какую долю покупок составляют знакомые товары?",
        loc="left",
        fontsize=16,
        fontweight="bold",
        color="#182E54",
        pad=32,
    )
    count = f"{len(stats):,}".replace(",", " ")
    ax.text(
        0,
        1.035,
        f"{period}   /   Клиентов в выборке — {count}. Первый заказ задаёт историю.",
        transform=ax.transAxes,
        fontsize=10.5,
        color="#465970",
    )
    ax.set_xlabel("Доля повторных позиций у клиента", labelpad=10)
    ax.set_ylabel("Количество клиентов", labelpad=10)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 10))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DEE6EB")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#AABAC9")
    ax.tick_params(length=0, pad=7, colors="#35465B")
    fig.tight_layout()
    return fig


def plot_volume_shares(segments: pd.DataFrame) -> Figure:
    """Сравнить вклад каждой группы при равном весе клиентов и позиций."""
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=110)
    y = pd.RangeIndex(len(segments))
    for key, label, offset, color in [
        ("customers", "Доля клиентов", -0.18, "#254775"),
        ("items", "Доля позиций", 0.18, "#33918D"),
    ]:
        share = 100 * segments[key] / segments[key].sum()
        bars = ax.barh(y + offset, share, height=0.32, color=color, label=label)
        ax.bar_label(
            bars,
            labels=[f"{x:.1f}%".replace(".", ",") for x in share],
            padding=6,
            color="#243959",
            fontsize=10,
        )

    ax.set_yticks(y, labels=segments.index.astype(str))
    ax.invert_yaxis()
    ax.set_xlim(0, 1.2 * max(bar.get_width() for bar in ax.patches))
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=10, colors="#35465B", labelsize=10.5)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=10.5)
    ax.set_title(
        "Как распределены клиенты и товарные позиции",
        color="#182E54",
        fontsize=16,
        fontweight="bold",
        loc="left",
        pad=32,
    )
    ax.text(
        0,
        1.035,
        "Группы по числу позиций у покупателя после первого заказа",
        transform=ax.transAxes,
        fontsize=10.5,
        color="#465970",
    )
    fig.tight_layout()
    return fig


def save_reports(first: pd.DataFrame, purchases: pd.DataFrame, folder: Path) -> None:
    """Сохранить рисунки и старый расчёт для сравнения за один и тот же период."""
    history = purchases[purchases["ordered_at"] < "2010-12-10"]
    stats = customer_stats(mark_repeats(history))

    # В первом варианте считали все положительные строки с известным клиентом.
    initial = first[first["customer_id"].notna() & (first["quantity"] > 0)]
    initial = initial.sort_values("ordered_at", kind="stable").drop_duplicates(POSITION_KEY)
    first_order = initial.groupby("customer_id")["invoice"].transform("first")
    initial["is_first"] = initial["invoice"] == first_order
    initial["is_repeat"] = initial.duplicated(["customer_id", "item_id"])

    comparison = pd.DataFrame(
        [summarize(customer_stats(initial)), summarize(stats)],
        index=["Первоначальный расчёт", "После очистки"],
    )
    for column in ["customers", "total_items", "repeat_items"]:
        comparison[column] = comparison[column].astype(int)

    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(folder / "repeat_summary.csv", index_label="version", float_format="%.6f")

    dates = history["ordered_at"]
    period = f"{dates.min():%d.%m.%Y} – {dates.max():%d.%m.%Y}"
    fig = plot_repeat_rates(stats, period)
    fig.savefig(figures / "repeat_rate.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    groups = pd.cut(
        stats["total_items"],
        bins=[0, 9, 29, 99, 299, float("inf")],
        labels=["1–9", "10–29", "30–99", "100–299", "300 и больше"],
    )
    segments = stats.groupby(groups, observed=True).agg(
        customers=("customer_id", "size"), items=("total_items", "sum")
    )
    fig = plot_volume_shares(segments)
    fig.savefig(figures / "volume_shares.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
