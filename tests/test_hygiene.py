import ast
import io
import tokenize
from pathlib import Path

from faithlab.config import load_config

ROOT = Path(__file__).parent.parent


def sources() -> list[Path]:
    return sorted([*(ROOT / "src").rglob("*.py"), *(ROOT / "tests").rglob("*.py")])


def test_no_comments_or_docstrings() -> None:
    for path in sources():
        text = path.read_text()
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        assert not [t for t in tokens if t.type == tokenize.COMMENT], path
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                assert ast.get_docstring(node) is None, path


def test_configs_load() -> None:
    names = {load_config(p).name for p in (ROOT / "configs").glob("*.json")}
    assert names == {"smoke", "pilot", "kaggle-3b"}
