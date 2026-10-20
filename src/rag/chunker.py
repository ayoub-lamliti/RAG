from langchain_text_splitters import RecursiveCharacterTextSplitter
from .model import FileKind, Chunk
class TextChunker():
    def __init__(
        self,
        chunk_size: int = 2000,
    ) -> None:
        self._chunk_size = chunk_size

    def chunk(kind: FileKind, file_path: str, content: str) -> list[Chunk]:
        ...
