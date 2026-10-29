from pathlib import Path
import re

class CodeTokenizer:
    def __init__(self): ...

    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text)
    def _split_identifier(self, word: str) -> list[str]: ...
