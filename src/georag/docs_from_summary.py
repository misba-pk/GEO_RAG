""" turn the Copernicus summary tables into text documents for RAG.

Each table row becomes one sentence, e.g.
  "Copernicus EMSR517, area 15 Bad Neuenahr-Ahrweiler Grading: residential buildings
   (built-up): 738 destroyed, 4,829 damaged, 1,075 possibly damaged, 6,642 total affected,
   6,642 total in area."
Every document gets a label card: source, date, phase, language and location (the AOI polygon).
"""
import json
from pathlib import Path

from dbfread import DBF
from openpyxl import load_workbook

DATA = Path(__file__).resolve().parents[2] / "data"
EMS_DIR = DATA / "raw" / "emsr517"
OUT = DATA / "docs" / "copernicus_summary.jsonl"
UNITS = {"No.", "ha", "km"}


def observation_date(folder):
    """Latest post-event image date from the product's source table (dd/mm/yyyy -> yyyy-mm-dd)."""
    dates = []
    for dbf in folder.glob("*_source_*.dbf"):
        for raw in DBF(dbf):
            row = {k.lower(): str(v).strip() for k, v in raw.items()}  # tolerate case and padding
            if row.get("eventphase") == "Post-event" and row.get("src_date", "").count("/") == 2:
                d, m, y = row["src_date"].split("/")
                dates.append(f"{y}-{m}-{d}")
    return max(dates) if dates else None


def aoi_geometry(folder):
    files = list(folder.glob("*_areaOfInterestA_*.json"))
    return json.loads(files[0].read_text(encoding="utf-8"))["features"][0]["geometry"] if files else None


def table_rows(xlsx):
    """Yield (area title, category, item, unit, {column: value}) for every data row."""
    wb = load_workbook(xlsx, data_only=True)
    sheet = wb["Grading"] if "Grading" in wb.sheetnames else wb[wb.sheetnames[1]]
    rows = [[c if c is not None else "" for c in r] for r in sheet.iter_rows(values_only=True)]
    title = next(str(c) for r in rows for c in r if str(c).startswith("EMSR"))
    # The header row is the one containing "Unit of measurement"
    h = next(i for i, r in enumerate(rows) if any("Unit of measurement" in str(c) for c in r))
    unit_col = next(j for j, c in enumerate(rows[h]) if "Unit of measurement" in str(c))
    if not any(str(r[unit_col]).strip() in UNITS for r in rows[h + 1:] if len(r) > unit_col):
        unit_col += 1  # the label sits one column left of the units
    headers = {j: " ".join(str(c).split()).strip("* ").lower().replace("aoi", "area")
               for j, c in enumerate(rows[h]) if j > unit_col and c}
    category = ""
    for r in rows[h + 1:]:
        r = r + [""] * (max(headers) + 1 - len(r))
        values = {headers[j]: r[j] for j in headers if str(r[j]).strip() not in ("", "NA")}
        if not values:
            continue  # empty or footnote row
        category = str(r[1]).strip() or category  # category is only written on its first row
        item = str(r[2]).strip() or category
        yield title, category, item, str(r[unit_col]).strip(), values


def fmt(v):
    """738 -> '738', 4829 -> '4,829', 262.726370284 -> '262.7'."""
    if isinstance(v, float) and not v.is_integer():
        return f"{v:,.1f}"
    return f"{int(v):,}" if isinstance(v, (int, float)) else str(v)


def sentence(title, category, item, unit, values, kind, date):
    unit_word = f" {unit}" if unit in ("ha", "km") else ""
    parts = [f"{fmt(v)}{unit_word} {k}" for k, v in values.items()]
    # Put product type and date INTO the text: the LLM reads the text, not the label card
    where = f"Copernicus {title.replace(' AOI:', ', area')} ({kind}, images up to {date})"
    subject = item.lower() if item == category else f"{item.lower()} ({category.lower()})"
    return f"{where}: {subject}: {', '.join(parts)}."


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    n = 0
    with OUT.open("w", encoding="utf-8") as out:
        for xlsx in sorted(EMS_DIR.glob("*/*_summaryTable_*.xlsx")):
            folder = xlsx.parent
            date, geom = observation_date(folder), aoi_geometry(folder)
            kind = "update" if "_MONIT" in folder.name else "first map"
            for i, row in enumerate(table_rows(xlsx)):
                doc = {"id": f"{folder.name}#{i}", "text": sentence(*row, kind, date),
                       "source": f"Copernicus EMS {folder.name} summary table",
                       "date": date, "phase": "post-event", "language": "en", "geometry": geom}
                out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                n += 1
            print(f"{folder.name}: date {date}")
    print(f"\nWrote {n} documents to {OUT.relative_to(DATA.parent)}")
    print("First line:\n " + OUT.read_text(encoding="utf-8").splitlines()[0][:300] if n else "")