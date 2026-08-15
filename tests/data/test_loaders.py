from pathlib import Path

from abex.data.loaders import load_csv


def test_load_csv_drops_unnamed_index_column(tmp_path: Path) -> None:
    csv_path = tmp_path / "exported.csv"
    csv_path.write_text(",user_id,metric\n0,1,10\n1,2,20\n", encoding="utf-8")

    df = load_csv(csv_path)

    assert list(df.columns) == ["user_id", "metric"]


def test_load_csv_keeps_real_columns_named_unnamed_like(tmp_path: Path) -> None:
    csv_path = tmp_path / "plain.csv"
    csv_path.write_text("user_id,metric\n1,10\n2,20\n", encoding="utf-8")

    df = load_csv(csv_path)

    assert list(df.columns) == ["user_id", "metric"]
