from pathlib import Path
import re
import bm25s


class CodeTokenizer:
    def __init__(self): ...

    def tokenize(self, text: str) -> list[str]:
        # return re.findall(r"\w+", text)
        return bm25s.tokenize(text, show_progress=False)
    def _split_identifier(self, word: str) -> list[str]: ...
