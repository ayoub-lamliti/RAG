from pathlib import Path


def split_text(content: str, seps: list[str], max_chunk: int) -> list[str]:
    if not content:
        return []
    if len(content) <= max_chunk:
        return [content]

    if not seps or seps[0] == "":
        return [content[:max_chunk]] + split_text(content[max_chunk:], seps, max_chunk)

    pieces = content.split(seps[0])
    pieces = [piece + seps[0] for piece in pieces[:-1]] + [pieces[-1]]

    _pieces: list[str] = []
    for piece in pieces:
        if not piece:
            continue
        if len(piece) <= max_chunk:
            _pieces.append(piece)
        else:
            _pieces.extend(split_text(piece, seps[1:], max_chunk))

    return _pieces


def chunking(
    content: str, seps: list[str] = ["\n\n", "\n", " ", ""], chunk_size: int = 200
) -> list[str]:
    pieces = split_text(content, seps, chunk_size)
    chunks: list[str] = []
    curr_chunk = ""

    for piece in pieces:
        if not piece:
            continue
        if len(curr_chunk) + len(piece) <= chunk_size:
            curr_chunk += piece
        else:
            chunks.append(curr_chunk)
            curr_chunk = piece
    if curr_chunk:
        chunks.append(curr_chunk)

    return chunks


file = Path("./README.md")
content = file.read_text(encoding="utf-8")
print(sum(len(l) for l in chunking(content)) == len(content))
