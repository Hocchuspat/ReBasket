from zipfile import ZipFile

import pandas as pd
import pytest

from rebasket.data import prepare_purchases, read_sheets
from rebasket.prepare import WORKBOOK, workbook


def line(**overrides):
    defaults = {
        "customer_id": 1,
        "invoice": "1",
        "ordered_at": pd.Timestamp("2010-02-01 10:00"),
        "item_id": "PADS",
        "description": "Cushion",
        "country": "UK",
        "quantity": 2,
        "price": 1.25,
    }
    return defaults | overrides


def test_filters_and_audit():
    rows = [
        line(),
        line(),
        line(invoice="C1", quantity=-1),
        line(invoice="C2"),
        line(customer_id=None),
        line(quantity=0),
        line(quantity=-1),
        line(price=0),
        line(item_id="POST"),
        line(item_id="23444"),
        line(item_id="23574"),
        line(item_id="SP1002"),
    ]
    purchases, cancellations, audit = prepare_purchases(pd.DataFrame(rows))
    assert set(purchases["item_id"]) == {"PADS", "SP1002"}
    assert set(cancellations["invoice"]) == {"C1", "C2"}
    assert audit["removed"].sum() + len(purchases) == len(rows)
    assert audit["rows"].is_monotonic_decreasing
    assert purchases["quantity"].sum() == 4


def test_prices_and_times_within_order():
    end = pd.Timestamp("2010-02-01 10:01")
    rows = [line(), line(item_id="21523"), line(price=2, quantity=3, ordered_at=end)]
    purchases, _, _ = prepare_purchases(pd.DataFrame(rows))
    assert len(purchases) == 2
    assert purchases["ordered_at"].eq(end).all()
    item = purchases.set_index("item_id").loc["PADS"]
    assert item["quantity"] == 5
    assert item["amount_gbp"] == pytest.approx(8.50)


def test_later_cancellation_does_not_change_previous_order():
    before, _, _ = prepare_purchases(pd.DataFrame([line()]))
    after, _, _ = prepare_purchases(
        pd.DataFrame(
            [
                line(),
                line(invoice="C9", ordered_at=pd.Timestamp("2010-05-01"), quantity=-2),
            ]
        )
    )
    pd.testing.assert_frame_equal(before, after)


def test_overlapping_sheets_and_mixed_identifiers(monkeypatch):
    first = pd.DataFrame(
        {
            "Invoice": [1],
            "StockCode": [12000],
            "InvoiceDate": ["2010-05-05"],
            "Description": ["cup"],
            "Price": [1.50],
            "Country": ["UK"],
            "Customer ID": [8.0],
            "Quantity": [1],
        }
    )
    second = first.assign(StockCode="12000", Invoice="1")

    def read_excel(path, *, sheet_name, engine):
        assert sheet_name is None
        return {"A": first, "B": second}

    monkeypatch.setattr(pd, "read_excel", read_excel)
    sheets = read_sheets("unused.xlsx")
    purchases, _, audit = prepare_purchases(pd.concat(sheets.values(), ignore_index=True))
    assert purchases.item_id.tolist() == ["12000"]
    assert purchases.quantity.tolist() == [1]
    assert audit.iloc[1].removed == 1


def test_wrong_file_never_replaces_workbook(tmp_path):
    with ZipFile(tmp_path / "online_retail_II.zip", "w") as archive:
        archive.writestr(WORKBOOK, b"wrong version")
    with pytest.raises(ValueError, match="UCI"):
        workbook(tmp_path)
    assert not (tmp_path / WORKBOOK).exists()


def test_missing_source_gives_download_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="--download"):
        workbook(tmp_path)
