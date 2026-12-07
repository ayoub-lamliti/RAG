text = """
[project]
name = "rag"
version = "0.1.0"
description = "Add your description here"
readme = "README.md"
authors = [
    { name = "ayoub-lamliti", email = "ayoublamliti118@gmail.com" }
]
requires-python = ">=3.14"
dependencies = [
    "bm25s>=0.3.14",
    "fire>=0.7.1",
    "flake8>=7.5.0",
    "langchain-text-splitters>=1.1.3",
    "mypy>=2.4.1",
    "pydantic>=2.14.1",
    "pytest>=9.2.0",
    "tqdm>=4.70.1",
]

[project.scripts]
rag = "rag:main"

[build-system]
requires = ["uv_build>=0.13.0,<0.14.0"]
build-backend = "uv_build"
"""

for i in range(0, len(text), 190):
    print(text[i:i+200])
    print("#"*100)