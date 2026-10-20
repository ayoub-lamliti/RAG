from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownTextSplitter, PythonCodeTextSplitter
from .model import FileKind, Chunk
from .constants import DEFAULT_MAX_CHUNK_SIZE

class TextChunker():
	def __init__(
		self,
		chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
	) -> None:
		self._chunk_size = chunk_size

	def chunk(self, kind: FileKind, file_path: str, content: str) -> list[Chunk]:
		if kind == FileKind.MARKDOWN:
			MarkdownTextSplitter(chunk_size=self._chunk_size).split_text(content)
