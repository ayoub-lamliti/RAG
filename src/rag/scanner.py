from pathlib import Path
from .model import FileKind


class CorpusScanner:
    def __init__(self, root: Path, suffix_map: dict[str, FileKind]):
        self._root = root
        self._suffix = suffix_map
