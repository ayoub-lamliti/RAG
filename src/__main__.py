# from pprint import pprint, pp
# from rag import (
#     BM25Index,
#     Retriever,
#     TextChunker,
#     CodeTokenizer,
#     CorpusScanner,
#     FileKind,
#     Chunk,
#     Indexer,
# )
# from pathlib import Path
# import time
# from rag.constants import DEFAULT_INDEX_DIR


# import bm25s

# if __name__ == "__main__":
#     # Example usage of the RAG components
#     # Initialize the components
#     bm25 = BM25Index()
#     chunker = TextChunker()
#     tokenizer = CodeTokenizer()
#     scanner = CorpusScanner(Path("data/raw/vllm-0.10.1"))

#     indexer = Indexer(scanner, chunker, tokenizer, bm25, DEFAULT_INDEX_DIR)

#     # Scan the corpus and chunk the text
#     corpus = scanner.scan()
#     print("Scanned Corpus:")
#     # pp(corpus)
#     all_chunks: list[Chunk] = []
#     t0 = time.perf_counter()
#     total_files = failed = total_chunks = max_len = 0
#     for kind, paths in corpus.items():
#         for path in paths:
#             try:
#                 with open(path, encoding="utf-8", newline="") as f:
#                     content = f.read()
#                 chunks = chunker.chunk(kind, path.as_posix(), content)
#             except (OSError, UnicodeDecodeError, ValueError) as e:
#                 failed += 1
#                 print(f"FAILED {path}: {e}")
#                 continue
#             total_files += 1
#             all_chunks.extend(chunks)
#             total_chunks += len(chunks)
#             max_len = max([max_len, *(len(c.text) for c in chunks)])
#     t_chunk = time.perf_counter() - t0
#     print(
#         f"files={total_files} failed={failed} chunks={len(all_chunks)} "
#         f"max_len={max((len(c.text) for c in all_chunks), default=0)} "
#         f"chunking={t_chunk:.1f}s"
#     )

#     t0 = time.perf_counter()
#     # tokenized = [tokenizer.tokenize(c.text) for c in all_chunks]
#     tokenized = tokenizer.tokenize([c.text for c in all_chunks])
#     t_tok = time.perf_counter() - t0
#     empty = sum(1 for t in tokenized if not t)
#     print(f"tokenizing={t_tok:.1f}s empty_token_lists={empty}")

#     t0 = time.perf_counter()
#     bm25.build(tokenized)

#     t_bm25 = time.perf_counter() - t0
#     print(f"bm25 build={t_bm25:.1f}s total={t_chunk + t_tok + t_bm25:.1f}s")

#     # query = "What is the vLLM?"
#     # result = bm25.search(tokenizer.tokenize(query), 10)
#     # print(result)
#     print("-" * 100)
#     # bm25.save(DEFAULT_INDEX_DIR)
#     # cls = bm25.load(DEFAULT_INDEX_DIR)

#     # result = cls.search(tokenizer.tokenize(query), 10)
#     # print(result)

#     t0 = time.perf_counter()
#     n = indexer.build()
#     print("build", n, f"{time.perf_counter() - t0:.1f}s")

#     t0 = time.perf_counter()
#     chunks = Indexer.load_chunks(Path("data/processed"))
#     bm25 = BM25Index.load(Path("data/processed/bm25"))
#     print("load", len(chunks), bm25._num_docs, f"{time.perf_counter() - t0:.1f}s")


import time
from pathlib import Path
from rag.retriever import Retriever
from rag.tokenizer import CodeTokenizer

t0 = time.perf_counter()
retriever = Retriever(Path("data/processed"), CodeTokenizer())


want = ("docs/serving/openai_compatible_server.md",
        "vllm/entrypoints/openai/api_server.py")
sources = retriever.search("How to configure the OpenAI server?", 50)
for rank, s in enumerate(sources, 1):
    if s.file_path.endswith(want):
        print(rank, s.file_path, s.first_character_index, s.last_character_index)
print("found:", sum(s.file_path.endswith(want) for s in sources), "of 2 files")