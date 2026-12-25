"""Scan a corpus directory and classify supported source files."""

from pathlib import Path
from .model import FileKind

SUFFIX_DEFAULT = {
    ".py": FileKind.PYTHON,
    ".md": FileKind.MARKDOWN,
    ".txt": FileKind.MARKDOWN,
}


class Scanner:
    """Discover supported files beneath a configured corpus root."""

    def __init__(self, root: str):
        """Initialize the scanner with the corpus directory path."""
        self._root = Path(str(root))

    def scan(self) -> dict[FileKind, list[Path]]:
        """Return supported files grouped by their detected file kind."""
        if not self._root.is_dir():
            raise FileNotFoundError(f"Corpus root not found: {self._root}")
        found: dict[FileKind, list[Path]] = {kind: [] for kind in FileKind}
        for path in sorted(self._root.rglob("*")):
            if not path.is_file():
                continue
            kind = SUFFIX_DEFAULT.get(path.suffix.lower())
            if kind is not None:
                found[kind].append(path)
        return found
