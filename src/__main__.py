from fire import Fire
from rag.cli import Cli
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
        print(
            "Usage: uv run -m src <command> [<args>]\n\n"
            "Commands:\n"
            "  index --max_chunk_size <int>\n"
            "                   Split source files into chunks and build the index\n"
            "  search <query> --k <int>\n"
            "                   Retrieve relevant chunks for a question\n"
            "  search_dataset --dataset_path <path> --k <int> --save_directory <dir>\n"
            "                   Retrieve relevant chunks for dataset questions\n"
            "  answer <query> --k <int>\n"
            "                   Answer a question using retrieved chunks\n"
            "  answer_dataset --student_search_results_path <path> --save_directory <dir>\n"
            "                   Answer dataset questions using retrieved chunks\n"
            "  evaluate --student_search_results_path <path> --dataset_path <path>\n"
            "                   Measure recall against a ground-truth dataset\n"
        )
        sys.exit()
    Fire(Cli)
