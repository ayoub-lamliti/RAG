from pydantic import BaseModel, ValidationError
from pathlib import Path
from rag.model import RagDataset
from pprint import pp


def _load_model[T: BaseModel](model: type[T], path: Path) -> T:
    try:
        with open(path, encoding="UTF-8") as file:
                result = file.read()
        return model.model_validate_json(result)
    except ValidationError as err:
        raise ValueError(f"Validation error: {err.errors()[0]['msg']}")


res = _load_model(RagDataset, Path(
    "data/datasets_public/public/AnsweredQuestions/dataset_code_public.json"))

print(res.rag_questions)
