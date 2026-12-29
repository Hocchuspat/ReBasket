import pandas as pd

from rebasket.ranking_data import combine, make_month


def test_repeated_items_and_popular_fallback():
    assert combine(["A", "B"], ["B", "C"], ["A", "D", "E"], 4) == ["A", "B", "C", "D"]


def test_future_basket_changes_only_labels():
    data = pd.DataFrame(
        [
            (1, "A", "old1", "2011-09-10"),
            (1, "B", "old1", "2011-09-10"),
            (2, "A", "old2", "2011-09-21"),
            (1, "A", "first", "2011-10-01"),
            (1, "B", "later", "2011-10-10"),
            (3, "new", "cold", "2011-10-08"),
        ],
        columns=["customer_id", "item_id", "invoice", "ordered_at"],
    )
    data["ordered_at"] = pd.to_datetime(data["ordered_at"])
    rows, targets, baseline = make_month(data, "2011-10-01", k=2)
    assert targets.to_dict() == {1: {"A"}, 3: {"new"}}
    assert baseline[3] == ["A", "B"]
    assert rows[rows.customer_id == 3].target.sum() == 0
    assert rows[rows.customer_id == 3].days_ago.eq(-1).all()
    assert rows[rows.customer_id == 1].target.sum() == 1

    data.loc[data.invoice == "first", "item_id"] = "new"
    changed, _, _ = make_month(data, "2011-10-01", k=2)
    assert changed.target.sum() == 0
    pd.testing.assert_frame_equal(rows.drop(columns="target"), changed.drop(columns="target"))
