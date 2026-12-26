"""Command-line operations for indexing, searching, and evaluating RAG data."""

from pathlib import Path
from tqdm import tqdm
from pydantic import validate_call, StrictInt
from .bm25 import Bm25
from .chunker import Chunker
from .constants import (
    BOLD,
    CHUNKS_FILENAME,
    DEFAULT_INDEX_DIR,
    INDEX_FILENAME,
    CORPUS_PREFIX,
    GREEN,
    YELLOW,
    RESET,
)
from .scanner import Scanner
from .indexer import Indexer
from .utils import error_handler, tokenize, read_file, load_model
from .evaluator import Evaluator
from .retriever import Retriever
from .model import (
    Chunk,
    MinimalSource,
    StudentSearchResults,
    RagDataset,
    UnansweredQuestion,
    AnsweredQuestion,
    MinimalSearchResults,
    FileKind,
    MinimalAnswer,
    StudentSearchResultsAndAnswer,
)
from .llm import LLM


class Cli:
    """Command-line operations for indexing, searching,
    and evaluating RAG data."""

    @staticmethod
    @error_handler
    def retrieve_top_k(
        query: str | None = None,
        k: int = 10,
    ) -> list[MinimalSource]:
        """Retrieve the top matching sources for a search query."""
        if k < 0:
            raise ValueError("k must be a non-negative integer")
        if k == 0 or not query or not query.strip():
            return []
        index = Indexer.load(f"{DEFAULT_INDEX_DIR}/{INDEX_FILENAME}")
        chunks = Chunker.load(f"{DEFAULT_INDEX_DIR}/{CHUNKS_FILENAME}")
        bm25 = Bm25(chunks, index)
        retriever: Retriever = Retriever(bm25)
        query_tokens = tokenize(query)
        result: list[MinimalSource] = retriever.retrieve(
            query_tokens, chunks, k, default_desc=f"{BOLD}Searching{RESET}"
        )
        return result

    @error_handler
    @validate_call
    def search(self, query: str, k: StrictInt = 10) -> str:
        """Search for a query and format the matching source locations."""
        result = [
            (f"{r.file_path} [{r.first_character_index}:"
             f"{r.last_character_index}]")
            for r in self.retrieve_top_k(query, k)
        ]
        return "\n".join(result)

    @staticmethod
    @error_handler
    @validate_call
    def index(max_chunk_size: StrictInt = 2000,
              corpus_dir: str = CORPUS_PREFIX,
              index_dir: str = DEFAULT_INDEX_DIR,
              ) -> None:
        """Scan, chunk, and index the configured document corpus."""
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be a positive integer")
        if max_chunk_size > 2000:
            print(
                f"{BOLD}{YELLOW}Warning{RESET}: max_chunk_size exceeds "
                f"the recommended value of 2000 ({max_chunk_size})."
            )
        scanner = Scanner(corpus_dir)
        founds: dict[FileKind, list[Path]] = scanner.scan()
        total = sum(len(paths) for paths in founds.values())
        if total == 0:
            raise ValueError("No supported documents found in the corpus")
        chunker = Chunker()
        chunks: list[Chunk] = []
        with tqdm(
            total=total,
            desc=f"{BOLD}Chunking{RESET}",
            colour="green",
            unit="file"
        ) as bar:
            for kind, paths in founds.items():
                for path in paths:
                    chunks.extend(
                        chunker.chunk(
                            read_file(path),
                            path.as_posix(),
                            kind,
                            max_chunk_size,
                        )
                    )
                    bar.update(1)
        chunker.save(f"{index_dir}/{CHUNKS_FILENAME}", chunks)
        indexer = Indexer(chunks)
        indexer.indexing()
        indexer.save(f"{index_dir}/{INDEX_FILENAME}")
        print(f"Ingestion complete! Indices saved under {index_dir}")

    @staticmethod
    @error_handler
    @validate_call
    def search_dataset(dataset_path: str, k: StrictInt, save_directory: str) -> None:
        """Retrieve sources for unanswered dataset questions
        and save results."""
        print(
            f"{BOLD}{GREEN}Searching dataset:{RESET} "
            f"{Path(dataset_path).name} {BOLD}{GREEN}with{RESET} k={k}"
            f" {BOLD}{GREEN}is in progress...{RESET}"
        )
        if k < 0:
            raise ValueError("k must be a non-negative integer")
        questions = load_model(dataset_path, RagDataset)
        unanswered_question = [
            q for q in questions.rag_questions
            if isinstance(q, UnansweredQuestion)
        ]
        if k == 0:
            items = [
                MinimalSearchResults(
                    question_id=q.question_id,
                    question=q.question,
                    retrieved_sources=[],
                )
                for q in unanswered_question
            ]
        else:
            index = Indexer.load(f"{DEFAULT_INDEX_DIR}/{INDEX_FILENAME}")
            chunks = Chunker.load(f"{DEFAULT_INDEX_DIR}/{CHUNKS_FILENAME}")
            bm25 = Bm25(chunks, index)
            retriever: Retriever = Retriever(bm25)
            items = []
            for q in tqdm(
                unanswered_question,
                desc=f"{BOLD}Searching{RESET}",
                colour="green",
                unit="question"
            ):
                items.append(
                    MinimalSearchResults(
                        question_id=q.question_id,
                        question=q.question,
                        retrieved_sources=retriever.retrieve(
                            tokenize(q.question), chunks, k, disable=True
                        ),
                    )
                )
        result = StudentSearchResults(search_results=items, k=k)
        path_to_save = Path(save_directory, Path(dataset_path).name)
        path_to_save.parent.mkdir(parents=True, exist_ok=True)
        path_to_save.write_text(
            result.model_dump_json(indent=4), encoding="utf-8")
        print("Saved student_search_results to", save_directory)

    @staticmethod
    @error_handler
    @validate_call
    def evaluate(student_search_results_path: str, dataset_path: str) -> None:
        """Evaluate saved search results against the reference dataset."""
        print(
            f"{BOLD}{GREEN}Evaluating student search results{RESET} "
            f"{Path(student_search_results_path).name}"
            f" {BOLD}{GREEN}is in progress...{RESET}"
        )
        results = load_model(student_search_results_path, StudentSearchResults)
        truth = load_model(dataset_path, RagDataset)
        evaluator: Evaluator = Evaluator()
        ks = [k for k in (1, 3, 5, 10) if k <= results.k] or [results.k]
        scores = evaluator.recall_at_k(results, truth, ks)
        truth_ids = {
            q.question_id for q in truth.rag_questions
            if isinstance(q, AnsweredQuestion)
        }
        result_ids = {q.question_id for q in results.search_results}
        missing = len(truth_ids - result_ids)
        if missing > 0:
            print(
                (f"{BOLD}{YELLOW}Warning{RESET}: {missing}"
                 " questions are missing...")
            )
        else:
            print("Total number of questions found: ", len(truth_ids))
        print("\nEvaluation Results:\n")
        print(f"Questions evaluated: {len(truth_ids)}")
        for k, score in scores.items():
            print(f"{GREEN} => Recall@{k}:{RESET} {score:.3f} ({score:.1%})")

    @error_handler
    @validate_call
    def answer(self, query: str, k: StrictInt = 10) -> str:
        """Retrieve relevant sources and generate an answer to a query."""
        if k <= 0:
            raise ValueError("k must be a positive integer")
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")
        print(
            f"{BOLD}{GREEN}Answering the question{RESET} "
            f"'{query}' {BOLD}{GREEN}with{RESET} k={k} "
            f"{BOLD}{GREEN}is in progress...{RESET}"
        )
        resources = self.retrieve_top_k(query, k)
        llm = LLM()
        result = llm.generate(query, resources)
        return (
            f"{BOLD}{GREEN}The answer of the question{RESET}"
            f" '{query}':\n{result}"
        )

    @error_handler
    @validate_call
    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str
    ) -> None:
        """Generate answers for a saved search-result dataset and save them."""
        print(
            f"{BOLD}{GREEN}Answering the questions in{RESET} "
            f"{Path(student_search_results_path).name}"
            f" {BOLD}{GREEN}is in progress...{RESET}"
        )
        student_search_results = load_model(
            student_search_results_path, StudentSearchResults
        )
        search_results = student_search_results.search_results
        k = student_search_results.k
        list_answers: list[MinimalAnswer] = []
        if search_results:
            llm = LLM()
            for r in tqdm(
                    search_results,
                    desc=f"{BOLD}Answering{RESET}",
                    colour="green",
                    unit="question"
            ):
                list_answers.append(
                    MinimalAnswer(
                        question_id=r.question_id,
                        question=r.question,
                        retrieved_sources=r.retrieved_sources,
                        answer=llm.generate(
                            r.question, r.retrieved_sources
                        ),
                    )
                )

        result = StudentSearchResultsAndAnswer(
            search_results=list_answers, k=k)
        path_to_save = Path(save_directory, Path(
            student_search_results_path).name)
        path_to_save.parent.mkdir(parents=True, exist_ok=True)
        path_to_save.write_text(
            result.model_dump_json(indent=4), encoding="utf-8")
        print(
            f"{BOLD}Loaded {len(search_results)} "
            f"questions ... Processed{RESET}"
            f" {len(list_answers)} of {len(search_results)} questions"
        )
        print(
            f"{BOLD}Saved student_search_results_and_answer to"
            f" {save_directory}{RESET}"
        )
