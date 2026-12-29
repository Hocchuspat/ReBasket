"""Переход от строк исходной книги к товарам в заказах."""

from pathlib import Path

import pandas as pd

COLUMNS = {
    "Invoice": "invoice",
    "InvoiceDate": "ordered_at",
    "Customer ID": "customer_id",
    "StockCode": "item_id",
    "Description": "description",
    "Quantity": "quantity",
    "Price": "price",
    "Country": "country",
}
ORDER_KEY = ["customer_id", "invoice"]
POSITION_KEY = [*ORDER_KEY, "item_id"]

# Коды проверены по Description. Товары с буквами в коде (включая PADS) сохраняем.
SERVICE_CODES = {
    "POST",
    "C2",
    "DOT",
    "23444",
    "23574",  # доставка и упаковка
    "ADJUST",
    "ADJUST2",
    "BANK CHARGES",
    "D",
    "M",
    "AMAZONFEE",
    "CRUK",
    "B",
    "S",
    "TEST001",
    "TEST002",
}


def read_sheets(path: Path) -> dict[str, pd.DataFrame]:
    """Привести типы двух листов к единой схеме до поиска дубликатов."""
    sheets = pd.read_excel(path, sheet_name=None, engine="calamine")
    for name, sheet in sheets.items():
        missing = COLUMNS.keys() - set(sheet.columns)
        if missing:
            raise ValueError(f"{name}: отсутствуют столбцы {sorted(missing)}")
        df = sheet[list(COLUMNS)].rename(columns=COLUMNS)
        for column in ("invoice", "item_id", "description", "country"):
            df[column] = df[column].astype("string")
        for column in ("invoice", "item_id"):
            df[column] = df[column].str.strip().str.upper().replace("", pd.NA)
        df["customer_id"] = df["customer_id"].astype("Int64")
        df["ordered_at"] = pd.to_datetime(df["ordered_at"], errors="raise")
        for column in ("quantity", "price"):
            df[column] = pd.to_numeric(df[column], errors="raise")
        sheets[name] = df
    return sheets


def prepare_purchases(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Вернуть позиции заказов, отмены и число оставшихся записей после каждого шага."""
    steps = []

    def record(stage: str, table: pd.DataFrame) -> None:
        steps.append(
            {
                "stage": stage,
                "removed": steps[-1]["rows"] - len(table) if steps else 0,
                "rows": len(table),
                "customers": table["customer_id"].nunique(),
                "invoices": table["invoice"].nunique(),
                "items": table["item_id"].nunique(),
            }
        )

    record("Все строки", raw)
    # Имя листа не входит в ключ. Перекрытие листов тоже даёт точные копии.
    lines = raw.drop_duplicates()
    record("Без полных дублей", lines)

    cancelled = lines["invoice"].str.startswith("C", na=False)
    cancellations = lines.loc[cancelled].copy()
    lines = lines.loc[~cancelled]
    record("Без отмен", lines)
    lines = lines.dropna(subset=[*POSITION_KEY, "ordered_at"])
    record("Заполнены ключи и время", lines)
    lines = lines.loc[lines["quantity"].gt(0) & lines["price"].gt(0)]
    record("Количество и цена выше нуля", lines)
    lines = lines.loc[~lines["item_id"].isin(SERVICE_CODES)].copy()
    record("Без служебных кодов", lines)
    if lines.empty:
        raise ValueError("После очистки не осталось покупок. Проверьте столбцы и фильтры.")

    # В одном чеке бывают разные минуты и разные цены на один товар.
    # Заказ становится известен целиком с последней товарной строки.
    lines = lines.sort_values("ordered_at", kind="stable")
    lines["ordered_at"] = lines.groupby(ORDER_KEY, sort=False)["ordered_at"].transform("max")
    lines["amount_gbp"] = lines["quantity"] * lines["price"]
    purchases = (
        lines.groupby(POSITION_KEY, as_index=False, sort=False)
        .agg(
            ordered_at=("ordered_at", "max"),
            quantity=("quantity", "sum"),
            amount_gbp=("amount_gbp", "sum"),
            description=("description", "last"),
            country=("country", "last"),
        )
        .sort_values(["ordered_at", *POSITION_KEY], ignore_index=True)
    )
    record("Одна позиция на товар в чеке", purchases)
    return purchases, cancellations, pd.DataFrame(steps)
