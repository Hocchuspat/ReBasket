import hashlib
from zipfile import ZipFile

import pandas as pd
import pytest
from openpyxl import Workbook

from rebasket import prepare
from rebasket.data import COLUMNS
from rebasket.repeat import customer_stats, mark_repeats, summarize


def test_from_archive_to_statistics(tmp_path, monkeypatch):
    """Весь путь без сети и без копии датасета в Git."""
    book = Workbook()
    first = book.active
    second = book.create_sheet()
    for sheet in (first, second):
        sheet.append(list(COLUMNS))
        sheet.append([100, "2010-12-01", 1, "1234A", "cup", 2, 1.0, "UK"])
    second.append([101, "2010-12-02", 1, "1234A", "cup", 1, 1.0, "UK"])
    second.append([101, "2010-12-02", 1, "45123", "pot", 1, 4.0, "UK"])
    second.append(["C102", "2010-12-03", 1, "45123", "pot", -1, 4.0, "UK"])
    xlsx = tmp_path / "source.xlsx"
    book.save(xlsx)
    monkeypatch.setattr(prepare, "SHA256", hashlib.sha256(xlsx.read_bytes()).hexdigest())
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    with ZipFile(raw / "online_retail_II.zip", "w") as archive:
        archive.write(xlsx, prepare.WORKBOOK)

    dataset = prepare.prepare(tmp_path)
    processed = tmp_path / "data/processed"
    saved = pd.read_parquet(processed / "purchases.parquet")
    pd.testing.assert_frame_equal(saved, dataset.purchases)
    assert len(saved) == 3
    assert pd.read_parquet(processed / "cancellations.parquet").invoice.tolist() == ["C102"]
    assert pd.read_csv(tmp_path / "reports/cleaning.csv").iloc[-1].rows == 3
    summary = summarize(customer_stats(mark_repeats(saved)))
    assert summary["customer_mean_pct"] == pytest.approx(50)


def test_root_from_notebooks(tmp_path, monkeypatch):
    (tmp_path / "src/rebasket").mkdir(parents=True)
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "notebooks").mkdir()
    monkeypatch.chdir(tmp_path / "notebooks")
    assert prepare.project_root() == tmp_path.resolve()
