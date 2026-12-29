"""Подготовка кандидатов для ранжирования по правилам ноутбука 04."""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def find_neighbors(history):
    """Десять соседей каждого товара по общим покупателям."""
    pairs = history[["customer_id", "item_id"]].drop_duplicates()
    matrix = (
        pairs.assign(bought=1)
        .pivot(index="customer_id", columns="item_id", values="bought")
        .fillna(0)
        .astype("uint8")
    )
    similarity = pd.DataFrame(
        cosine_similarity(matrix.T), index=matrix.columns, columns=matrix.columns
    )
    neighbors = {}
    for item in similarity.index:
        row = similarity.loc[item].drop(item).sort_values(ascending=False).head(10)
        neighbors[item] = list(row.items())
    return neighbors


def item_scores(items, neighbors):
    scores = {}
    for item in sorted(items):
        for neighbor, similarity in neighbors[item]:
            scores[neighbor] = scores.get(neighbor, 0) + similarity
    return pd.Series(scores, dtype=float).sort_values(ascending=False)


def combine(personal, similar, popular, k):
    """Чередуем источники, затем заполняем свободные места популярными товарами."""
    selected = []
    seen = set()
    for pos in range(k):
        for items in (personal, similar):
            if pos < len(items) and items[pos] not in seen:
                selected.append(items[pos])
                seen.add(items[pos])
                if len(selected) == k:
                    return selected
    for item in popular:
        if item not in seen:
            selected.append(item)
            seen.add(item)
            if len(selected) == k:
                break
    return selected


def make_candidates(history, customers, k):
    """Вход содержит только историю до прогноза и идентификаторы покупателей."""
    neighbors = find_neighbors(history)
    buyers = history.groupby("item_id")["customer_id"].nunique().sort_values(ascending=False)
    popular = buyers.index.tolist()
    counts = history.groupby(["customer_id", "item_id"])["invoice"].nunique()
    orders = counts.reset_index(name="purchase_count").sort_values(
        "purchase_count", ascending=False
    )
    personal_lists = orders.groupby("customer_id")["item_id"].agg(list).astype(object).map(list)

    rows = []
    baseline = {}
    for customer in customers:
        personal = personal_lists.get(customer, [])
        scores = item_scores(personal, neighbors)
        selected = combine(personal, scores.index.tolist(), popular, k)
        baseline[customer] = combine(personal, [], popular, 10)
        for position, item in enumerate(selected, start=1):
            rows.append((customer, item, position, scores.get(item, 0.0)))

    frame = pd.DataFrame(rows, columns=["customer_id", "item_id", "position", "knn_score"])
    frame["buyers"] = frame["item_id"].map(buyers)
    return frame, baseline


def make_month(data, month, k=100):
    """Одна строка на пару клиент и товар. Полная корзина хранится отдельно."""
    start = pd.Timestamp(month)
    end = start + pd.DateOffset(months=1)
    history = data[data["ordered_at"] < start]
    future = data[(data["ordered_at"] >= start) & (data["ordered_at"] < end)]
    first_date = future.groupby("customer_id")["ordered_at"].transform("min")
    first = future[future["ordered_at"] == first_date]
    targets = first.groupby("customer_id")["item_id"].agg(list).astype(object).map(set)

    frame, baseline = make_candidates(history, targets.index, k)
    frame["month"] = start
    frame["customer_orders"] = (
        frame["customer_id"]
        .map(history.groupby("customer_id")["invoice"].nunique())
        .fillna(0)
        .astype(int)
    )

    pairs = history.groupby(["customer_id", "item_id"]).agg(
        orders=("invoice", "nunique"), last_purchase=("ordered_at", "max")
    )
    frame = frame.join(pairs, on=["customer_id", "item_id"], validate="many_to_one")
    frame["orders"] = frame["orders"].fillna(0).astype(int)
    frame["days_ago"] = (start - frame.pop("last_purchase")).dt.days.fillna(-1).astype(int)

    # Только теперь используем состав следующей корзины для разметки.
    frame["target"] = [
        int(item in targets.at[user])
        for user, item in zip(frame["customer_id"], frame["item_id"], strict=True)
    ]
    assert frame.groupby("customer_id")["item_id"].nunique().eq(k).all()
    assert len(frame) == len(targets) * k
    return frame, targets, baseline
