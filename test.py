from pathlib import Path
from pprint import pp
from langchain_text_splitters import MarkdownTextSplitter

paths = Path("vllm-0.10.1").rglob("*.md")


path = next(Path("vllm-0.10.1").rglob("*.md"))

with open(path) as file:
    chunks = MarkdownTextSplitter(chunk_size=50).split_text(file.read())


print(chunks)