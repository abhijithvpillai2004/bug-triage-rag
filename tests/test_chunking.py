"""Basic unit tests for fixed-size and AST-aware chunkers."""

from pathlib import Path
from src.chunking import ast_chunk_file, fixed_size_chunk_file


SAMPLE_CODE = '''"""Sample module."""

def helper(x: int) -> int:
    """Double the input."""
    return x * 2


class Calculator:
    """Simple calculator class."""

    def add(self, a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    async def fetch_value(self) -> int:
        return 42
'''


def test_chunkers_extract_expected_symbols(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    sample_file = src_dir / "calc.py"
    sample_file.write_text(SAMPLE_CODE, encoding="utf-8")

    fixed = fixed_size_chunk_file(sample_file, tmp_path, chunk_chars=180, overlap_chars=40)
    assert len(fixed) >= 2
    assert all(c.file_path == "src/calc.py" for c in fixed)
    assert all(c.strategy == "fixed" for c in fixed)

    ast_chunks = ast_chunk_file(sample_file, tmp_path)
    symbols = {c.symbol_name for c in ast_chunks}
    assert "helper" in symbols
    assert "Calculator" in symbols
    assert "Calculator.add" in symbols
    assert "Calculator.fetch_value" in symbols
    assert all(c.file_path == "src/calc.py" for c in ast_chunks)
    assert all(c.start_line <= c.end_line for c in ast_chunks)


def test_ast_fallback_on_constants_only_file(tmp_path: Path) -> None:
    f = tmp_path / "constants.py"
    f.write_text("API_VERSION = '1.0'\nDEBUG = False\n", encoding="utf-8")

    chunks = ast_chunk_file(f, tmp_path)
    assert len(chunks) == 1
    assert chunks[0].symbol_type == "module_fallback"
