"""Tool 2, doctor directory: the model writes a SELECT, SQLite runs it in read-only mode."""

import re
import sqlite3
from contextlib import closing
from pathlib import Path

MAX_ROWS = 20

PROMPT = """[SQL]
You write one SQLite SELECT query that answers the request. Reply with the SQL only.
{schema}

Exact values you can filter on:
{values}

Rules:
- SELECT only, one statement, no comment.
- Three tables have a column called name: always write d.name, s.name or c.name.
- Join conditions only when the request names a condition. Filter only on what the request asks.
- When listing doctors, start from this query and change its WHERE:
  SELECT d.name, s.name AS specialty, d.city, d.fee_tnd, d.languages, d.available_days
  FROM doctors d JOIN specialties s ON s.id = d.specialty_id WHERE s.name = 'Dermatology' AND d.city = 'Nabeul'
- When the request names a condition, do not guess the specialty, filter on c.name only:
  SELECT d.name, s.name AS specialty, d.city, d.fee_tnd, d.languages, d.available_days
  FROM doctors d JOIN specialties s ON s.id = d.specialty_id JOIN conditions c ON c.specialty_id = d.specialty_id
  WHERE c.name = 'Acne' AND d.city = 'Monastir'
- For "how many" use COUNT(*), for an average AVG(d.fee_tnd).
- languages and available_days are comma-separated text. Only if the request names a language or a day,
  filter with LIKE '%<that word>%'. Otherwise never filter on them.
- Fees are in Tunisian dinars (TND).
"""


class SqlSearch:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)

    def _connect(self):
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found ({self.db_path}). Run: python db/seed.py")
        # mode=ro: SQLite itself refuses any write, whatever the model produces.
        return closing(sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True))

    def _prompt(self) -> str:
        with self._connect() as db:
            schema = "\n".join(r[0] for r in db.execute("SELECT sql FROM sqlite_master WHERE type='table'"))
            values = "\n".join(
                f"- {column}: " + ", ".join(r[0] for r in db.execute(f"SELECT DISTINCT {field} FROM {table}"))
                for column, field, table in [("specialties.name", "name", "specialties"),
                                             ("conditions.name", "name", "conditions"),
                                             ("doctors.city", "city", "doctors")])
        return PROMPT.format(schema=schema, values=values)

    def _run(self, sql: str):
        with self._connect() as db:
            cursor = db.execute(sql)
            return [c[0] for c in cursor.description], cursor.fetchmany(MAX_ROWS)

    def search(self, query: str, llm) -> list:
        system, request = self._prompt(), f"Request: {query}"
        for attempt in (1, 2):
            sql = clean_sql(llm.chat(system, request, "sql_generation"))
            check_read_only(sql)
            try:
                columns, rows = self._run(sql)
                break
            except sqlite3.Error as error:
                if attempt == 2:
                    raise ValueError(f"The SQL query failed twice: {error}") from error
                request = f"Request: {query}\nThis query failed: {sql}\nError: {error}\nWrite a corrected query."
        # AVG or MAX over nothing returns one row full of NULL: that is "nothing found" too.
        if not any(value is not None for row in rows for value in row):
            return []
        lines = [" | ".join(columns)] + [" | ".join(str(v) for v in row) for row in rows]
        # An average is just a number: without the unit the model invents a currency.
        unit = ", fees in Tunisian dinars (TND)" if "fee_tnd" in sql.lower() else ""
        return [{"type": "sql", "key": f"sql:{sql}", "title": f"Doctor directory (fictional), {len(rows)} row(s){unit}",
                 "content": "\n".join(lines), "url": "", "query": sql}]


def clean_sql(reply: str) -> str:
    """Keep the SQL when the model wraps it in a ```sql block."""
    block = re.search(r"```(?:sql)?\s*(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    return (block.group(1) if block else reply).strip().rstrip(";").strip()


def check_read_only(sql: str) -> None:
    if not re.match(r"(select|with)\b", sql, flags=re.IGNORECASE):
        raise PermissionError("Only SELECT queries are allowed on the doctor directory.")
