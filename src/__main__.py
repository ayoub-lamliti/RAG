"""Command-line entry point for the RAG package."""

from fire import Fire
from src.cli import Cli
import sys

if __name__ == "__main__":
    list_of_commands = {
        "search",
        "answer",
        "index",
        "search_dataset",
        "evaluate",
        "answer_dataset"
    }
    arguments = sys.argv[1:]
    if not arguments or arguments[0] not in list_of_commands:
        print("""Usage: uv run -m src <command> [<args>]\n
Commands:\n
  index --max_chunk_size <int>
                   Split source files into chunks and build the index
  search <query> --k <int>
                   Retrieve relevant chunks for a question
  search_dataset --dataset_path <path> --k <int> --save_directory <dir>
                   Retrieve relevant chunks for dataset questions
  answer <query> --k <int>
                   Answer a question using retrieved chunks
  answer_dataset --student_search_results_path <path> --save_directory <dir>
                   Answer dataset questions using retrieved chunks
  evaluate --student_search_results_path <path> --dataset_path <path>
                   Measure recall against a ground-truth dataset""")
        sys.exit()
    Fire(Cli)
