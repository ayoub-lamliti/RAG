from pathlib import Path
from pprint import pp
from langchain_text_splitters import MarkdownTextSplitter
import bm25s

paths = Path("vllm-0.10.1").rglob("*.md")


path = next(Path("vllm-0.10.1").rglob("*.md"))

with open(path) as file:
    corpus = MarkdownTextSplitter(chunk_size=50, chunk_overlap=10).split_text(file.read())

corpus_tokens = bm25s.tokenize(corpus)

retriever = bm25s.BM25()
print(
    retriever.index(corpus_tokens)
)