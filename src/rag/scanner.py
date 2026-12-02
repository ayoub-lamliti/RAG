from pathlib import Path
from .model import FileKind

SUFFIX_DEFAULT = {
    ".py": FileKind.PYTHON,
    ".md": FileKind.MARKDOWN,
    ".txt": FileKind.MARKDOWN,
}


class Scanner:
    def __init__(self, root: str):
        self._root = Path(root)

    def scan(self) -> dict[FileKind, list[Path]]:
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
