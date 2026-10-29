from pprint import pprint as p
from rag import BM25Index, Retriever, TextChunker, CodeTokenizer, CorpusScanner, FileKind
from pathlib import Path

if __name__ == "__main__":
    # Example usage of the RAG components
    # Initialize the components
    chunker = TextChunker(1000)
    tokenizer = CodeTokenizer()
    scanner = CorpusScanner(Path("data/raw/vllm-0.10.1"))

    # Scan the corpus and chunk the text
    corpus = scanner.scan()
    print("Scanned Corpus:")
    p(corpus)
    
    total_files = failed = total_chunks = max_len = 0
    for kind, paths in corpus.items():
        for path in paths:
            try:
                with open(path, encoding="utf-8", newline="") as f:
                    content = f.read()
                chunks = chunker.chunk(kind, path.as_posix(), content)
            except (OSError, UnicodeDecodeError, ValueError) as e:
                failed += 1
                print(f"FAILED {path}: {e}")
                continue
            total_files += 1
            total_chunks += len(chunks)
            max_len = max([max_len, *(len(c.text) for c in chunks)])
    print(f"Total files: {total_files}, Failed: {failed}, Total chunks: {total_chunks}, Max length: {max_len}")
    