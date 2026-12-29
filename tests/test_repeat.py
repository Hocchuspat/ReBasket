import pandas as pd
import pytest

from rebasket.repeat import customer_stats, mark_repeats, summarize


def events(rows):
    df = pd.DataFrame(rows, columns=["customer_id", "invoice", "item_id", "ordered_at"])
    df["ordered_at"] = pd.to_datetime(df["ordered_at"], unit="D")
    return df


def test_repeats_cover_all_previous_orders_and_ignore_input_order():
    df = events([(1, "b", "Y", 2), (1, "a", "X", 1), (1, "c", "X", 3), (2, "d", "X", 4)])
    stats = customer_stats(mark_repeats(df))
    assert stats.customer_id.tolist() == [1]
    assert stats.iloc[0].total_items == 2
    assert stats.iloc[0].repeat_items == 1
    assert stats.iloc[0].repeat_rate == 50


def test_simultaneous_orders_are_not_history_for_each_other():
    df = events(
        [(1, "a", "X", 1), (1, "b", "X", 1), (1, "c", "Y", 2), (1, "d", "Y", 2), (1, "d", "X", 2)]
    )
    marked = mark_repeats(df)
    assert marked.is_first.tolist() == [True, True, False, False, False]
    assert marked.is_repeat.tolist() == [False, False, False, False, True]
    assert customer_stats(marked).iloc[0].repeat_rate == pytest.approx(100 / 3)


def test_weighted_rate_and_customer_rate_have_different_denominators():
    df = events(
        [
            (1, "a", "A", 1),
            (1, "b", "A", 2),
            (2, "c", "B", 1),
            (2, "d", "C", 2),
            (2, "d", "D", 2),
            (2, "d", "A", 2),
        ]
    )
    summary = summarize(customer_stats(mark_repeats(df)))
    assert summary["customer_mean_pct"] == 50
    assert summary["item_weighted_pct"] == 25


def test_empty_cohort_has_no_rate():
    stats = customer_stats(mark_repeats(events([(1, "a", "X", 1)])))
    assert stats.empty
    with pytest.raises(ValueError, match="повторов"):
        summarize(stats)
