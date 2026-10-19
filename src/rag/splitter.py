from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
from abc import ABC, abstractmethod

class TextChunker():
    def __init__(
        self,
        paths: list[Path] = [],
        chunk_size: int = 2000,
        chunk_overlap: int = 0
    ) -> None:
        self._paths = paths
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._documents: list[str] = self._merge_sources()

    def split_text(self):
        ...
    def _merge_sources(self):
        for path in self._paths:
            with open(path) as file:
                self._documents.append(file.read())

class Splitter:
    def __init__(self):
        ...
    