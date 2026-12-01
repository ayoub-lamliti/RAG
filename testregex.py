text = "44 bm25 HTML5 BM25retriever ll_tt_dd 434mkm43"


import re

print(text)
print("-"*100)

reg = r"[a-z0-9]+"
result = re.findall(reg, text.lower())
print(result)
print(sum(len(s) if s else 1 for s in result))
print(len(result), len(text))
