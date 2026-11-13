from pydantic import BaseModel, ValidationError
from pathlib import Path
from rag.model import RagDataset
from pprint import pp


# def _load_model[T: BaseModel](path: str, model: type[T]) -> T:
#     file = Path(path)
#     if not file.is_file():
#         raise FileNotFoundError(f"File not found: {path}")
#     try:
#         return model.model_validate_json(file.read_text(encoding="utf-8"))
#     except ValidationError as e:
#         message = e.errors()[0]["msg"]
#         raise ValueError(
#             f"{path} is not a valid {model.__name__} file: {message}"
#         ) from e


# res = _load_model(
#     "data/datasets_public/public/AnsweredQuestions/dataset_code_public.json", RagDataset
# )

# print(res.rag_questions[0].question_id)


def chunking(content: str, seps: list[str] = ["\n\n", "\n", " ", ""], max_chunk: int = 200,) -> list[str]:
    if not seps:
        return []
    chunks: list[str] = []
    last_index = 0
    total = 0
    while True:
        chunk: str = ""
        for sep in seps:
            while True:
                stop_index = content.find(sep, last_index + 1)
                if stop_index != -1:
                    length = len(chunk) + (stop_index - last_index)
                    if length > max_chunk:
                        break
                    elif length <= max_chunk:
                        chunk += content[last_index:stop_index] + sep
                        last_index = stop_index + len(sep)
                else:
                    break
        if chunk:
            chunks.append(chunk)
            total += len(chunk)
        if total == len(content):
            break

    return chunks


file = Path("pyproject.toml")
content = file.read_text(encoding="utf-8")
for l in chunking(content, ["\n"], 50):
    print(l, "#"*100, sep="\n")
