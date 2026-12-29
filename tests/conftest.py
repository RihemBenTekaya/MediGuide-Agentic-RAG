import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


@pytest.fixture(scope="session")
def chunks(tmp_path_factory):
    """A small index built from the evaluation set shipped with the project."""
    rows = json.loads((ROOT / "data" / "processed" / "evaluation_set.json").read_text(encoding="utf-8"))
    path = tmp_path_factory.mktemp("index") / "chunks.json"
    path.write_text(json.dumps([
        {"id": f"eval_{i}", "content": row["Answer"][:800],
         "metadata": {"original_question": row["Question"], "source_url": "https://github.com/abachaa/MedQuAD"}}
        for i, row in enumerate(rows)
    ]), encoding="utf-8")
    return path
