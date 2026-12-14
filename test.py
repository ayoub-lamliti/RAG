from rag.model import MinimalSource
from pathlib import Path
from pydantic import BaseModel


def load[T: BaseModel](path: Path, model: type[T]) -> T:
    return model.model_validate_json(path.read_text(encoding="utf-8"))


print(
    load(Path("file_test.json"), MinimalSource).file_path
)
