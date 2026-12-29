"""Повторы считаются по кодам товаров, независимо от количества единиц."""

import pandas as pd


def mark_repeats(purchases: pd.DataFrame) -> pd.DataFrame:
    """Отметить первое время покупки клиента и товары из строго более ранних заказов."""
    first_order = purchases.groupby("customer_id")["ordered_at"].transform("min")
    first_item = purchases.groupby(["customer_id", "item_id"])["ordered_at"].transform("min")
    return purchases.assign(
        is_first=purchases["ordered_at"].eq(first_order),
        is_repeat=purchases["ordered_at"].gt(first_item),
    )


def customer_stats(marked: pd.DataFrame) -> pd.DataFrame:
    """Первая покупка задаёт историю. Клиенту без следующей покупки долю не назначаем."""
    stats = (
        marked.loc[~marked["is_first"]]
        .groupby("customer_id", as_index=False)
        .agg(total_items=("item_id", "size"), repeat_items=("is_repeat", "sum"))
    )
    stats["repeat_rate"] = 100 * stats["repeat_items"] / stats["total_items"]
    return stats


def summarize(stats: pd.DataFrame) -> pd.Series:
    """Доли в процентах. Для среднего по позициям вес клиента равен total_items."""
    if stats.empty:
        raise ValueError("Для расчёта повторов нужны покупки хотя бы в два разных момента.")
    total = stats["total_items"].sum()
    repeated = stats["repeat_items"].sum()
    return pd.Series(
        {
            "customers": len(stats),
            "total_items": int(total),
            "repeat_items": int(repeated),
            "median_pct": stats["repeat_rate"].median(),
            "customer_mean_pct": stats["repeat_rate"].mean(),
            "item_weighted_pct": 100 * repeated / total,
        }
    )
