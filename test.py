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
