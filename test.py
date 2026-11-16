from pathlib import Path
from pprint import pp


def split_text(content: str, seps: list[str], chunk_size: int) -> list[str]:
    if not content:
        return []
    if len(content) <= chunk_size:
        return [content]
    if not seps or seps[0] == "":
        return ([content[:chunk_size]] +
                split_text(content[:chunk_size], seps, chunk_size))

    _pieces: list[str] = []
    pieces = content.split(seps[0])
    pieces = [piece + seps[0] for piece in pieces[:-1]] + [pieces[-1]]
    for piece in pieces:
        if not piece:
            continue
        if len(piece) <= chunk_size:
            _pieces.append(piece)
        else:
            _pieces.extend(split_text(piece, seps[1:], chunk_size))
    return _pieces


def chunking(
    content: str, seps: list[str] = ["\n\n", "\n", " ", ""], chunk_size: int = 200, overlap: int = 20
) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")
    pieces = split_text(content, seps, chunk_size)
    chunks: list[str] = []
    window: list[str] = []
    curr_len = 0
    for piece in pieces:
        if curr_len + len(piece) <= chunk_size:
            window.append(piece)
            curr_len += len(piece)
        else:
            if window:
                chunks.append("".join(window))
            while window and (curr_len > overlap or len(piece) + curr_len > overlap):
                p = window.pop(0)
                curr_len -= len(p)
            window.append(piece)
            curr_len += len(piece)
    if window:
        chunks.append("".join(window))
    return chunks


file = Path("./src/rag/bm25.py")
content = file.read_text(encoding="utf-8")

seps_python = ["\nclass", "\ndef", "\n\tdef", "\n\n", "\n", " ", ""]
seps_text = ["\n\n", "\n", " ", ""]

type_text = chunking(content, overlap=0, seps=seps_python)
length = 0
for l in type_text:
    print(l, end="")
# print
# print(sum(len(l) for l in type_text), len(content))
