"""Подготовить общие для ноутбуков таблицы. Запуск из корня: python -m rebasket.prepare."""

import argparse
import hashlib
import shutil
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import certifi
import pandas as pd

from .data import prepare_purchases, read_sheets

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
WORKBOOK = "online_retail_II.xlsx"
SHA256 = "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"


def project_root() -> Path:
    """Работает и из корня, и из notebooks/."""
    here = Path.cwd()
    for path in (here, *here.parents):
        if (path / "pyproject.toml").is_file() and (path / "src/rebasket").is_dir():
            return path
    raise FileNotFoundError("Откройте проект ReBasket и запустите команду из его каталога.")


def workbook(raw_dir: Path, *, download: bool = False) -> Path:
    """Использовать локальный XLSX или архив. Загрузка из сети только по запросу."""
    path = raw_dir / WORKBOOK
    if not path.exists():
        archive = path.with_suffix(".zip")
        if not archive.exists():
            if not download:
                raise FileNotFoundError(
                    f"Нет {path}. Выполните python -m rebasket.prepare --download"
                )
            raw_dir.mkdir(parents=True, exist_ok=True)
            ctx = ssl.create_default_context(cafile=certifi.where())
            tmp = archive.with_suffix(".part")
            with (
                urllib.request.urlopen(URL, timeout=120, context=ctx) as source,
                tmp.open("wb") as out,
            ):
                shutil.copyfileobj(source, out)
            if not zipfile.is_zipfile(tmp):
                raise ValueError(f"Вместо архива UCI получен другой файл: {tmp}")
            tmp.replace(archive)
        with zipfile.ZipFile(archive) as z:
            contents = z.read(WORKBOOK)
        if hashlib.sha256(contents).hexdigest() != SHA256:
            raise ValueError(f"Содержимое {archive} отличается от исходной версии UCI.")
        path.write_bytes(contents)
    with path.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != SHA256:
            raise ValueError(
                f"Проверьте {path}. Контрольная сумма отличается от исходной версии UCI."
            )
    return path


@dataclass
class Dataset:
    sheets: dict[str, pd.DataFrame]
    purchases: pd.DataFrame
    audit: pd.DataFrame


def prepare(root: Path, *, download: bool = False) -> Dataset:
    """Прочитать исходник один раз и записать воспроизводимый набор данных."""
    source = workbook(root / "data/raw", download=download)
    sheets = read_sheets(source)
    raw = pd.concat(sheets.values(), ignore_index=True)
    purchases, cancellations, audit = prepare_purchases(raw)

    processed = root / "data/processed"
    reports = root / "reports"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(exist_ok=True)
    purchases.to_parquet(processed / "purchases.parquet", index=False)
    cancellations.to_parquet(processed / "cancellations.parquet", index=False)
    audit.to_csv(reports / "cleaning.csv", index=False)
    return Dataset(sheets, purchases, audit)


if __name__ == "__main__":
    from .plots import save_reports

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Скачать архив UCI, если его нет")
    args = parser.parse_args()
    root = project_root()
    dataset = prepare(root, download=args.download)
    save_reports(dataset.sheets["Year 2009-2010"], dataset.purchases, root / "reports")
    print(dataset.audit.to_string(index=False))
