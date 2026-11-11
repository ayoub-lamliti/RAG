from pathlib import Path
from pprint import pp
from anyio import sleep
from langchain_text_splitters import MarkdownTextSplitter, PythonCodeTextSplitter
import bm25s

# paths = Path("vllm-0.10.1").rglob("*.md")


# path = next(Path("vllm-0.10.1").rglob("*.md"))

# with open(path) as file:
#     content = file.read()
#     splitter = MarkdownTextSplitter(
#         chunk_size=50, chunk_overlap=10, add_start_index=True)
#     corpus = splitter.split_text(content)


# corpus_tokens = bm25s.tokenize(texts=corpus)
# query_tokens = bm25s.tokenize("information about vLLM")

# ret_no_corpus = bm25s.BM25(corpus=corpus)
# print(corpus_tokens)
# ret_no_corpus.index(corpus_tokens)
# docs_ids, scores = ret_no_corpus.retrieve(query_tokens, k=3)
# ret_no_corpus.save("data")
# print(docs_ids, scores)




# print("#"*100,)
# pp(corpus)
# print(
#     "-"*100,
#     content,
#     "-"*100,
#     corpus_tokens,
#     "-"*100,

#     sep="\n"
# )

def _check_int(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value}")
    
_check_int("mm", "True", 4)