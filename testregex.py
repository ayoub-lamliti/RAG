text = "Path TThe_stan_dard chunkOfLorem @22gmail25 13338 API HTML5"


import re

print(text)
print("-"*200)

reg = r"[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|[A-Z]?[a-z]+|[A-Z]+|\d+"
result = re.findall(reg, text)
print(result)
print(sum(len(s) if s else 1 for s in result))
print(len(result), len(text))
