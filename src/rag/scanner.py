from pathlib import Path
from .model import FileKind

DEFAULT_SUFFIX_MAP: dict[str, FileKind] = {
    ".py": FileKind.PYTHON,
    ".md": FileKind.MARKDOWN,
    ".txt": FileKind.MARKDOWN,
    ".rst": FileKind.MARKDOWN,
}


class CorpusScanner:
    def __init__(self, root: Path):
        self._root = root

    def scan(self) -> dict[FileKind, list[Path]]:
        if not self._root.is_dir():
            raise FileNotFoundError(f"Corpus root not found: {self._root}")
        found: dict[FileKind, list[Path]] = {kind: [] for kind in FileKind}
        for path in sorted(self._root.rglob("*")):
            if not path.is_file():
                continue
            kind = DEFAULT_SUFFIX_MAP.get(path.suffix.lower())
            if kind is not None:
                found[kind].append(path)
        return found
