import re

class CodeTokenizer:
    def __init__(self):
        self.regex = r"[a-z0-9]+"

    def tokenize(self, text: str) -> list[str]:
        return re.findall(self.regex, text.lower())
