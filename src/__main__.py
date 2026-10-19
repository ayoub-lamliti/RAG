from langchain_text_splitters import MarkdownTextSplitter, PythonCodeTextSplitter, CharacterTextSplitter
from pprint import pprint as p
if __name__ == "__main__":
    list_splitter: list = []
    with open("vllm-0.10.1/docs/cli/README.md") as file:
        document = file.read()
    # print(document)
    print("#"*200)
    # splitter = CharacterTextSplitter(
    #     chunk_size=100,
    #     chunk_overlap=10,
    #     separator=""
    #     )
    # list_splitter: list = splitter.split_text(document)
    # i = 0
    # count = 2
    # splitter = MarkdownHeaderTextSplitter([("#", "T"), ("##", "S")], return_each_line=True)
    # list_splitter = splitter.split_text(document)
    # for l in list_splitter:
    #     print(f"{l.page_content=} \n {l.metadata=} \n {len(l.page_content)=}", "-"*100, sep="\n")
    #     if (i:= i + 1) == count:
    #         break
    # i = 0
    # splitter = MarkdownHeaderTextSplitter([("#", "T"), ("##", "S")])
    # list_splitter = splitter.split_text(document)
    # for l in list_splitter:
    #     print(f"{l.page_content=} \n {l.metadata=} \n {len(l.page_content)=}", "-"*100, sep="\n")
    #     if (i:= i + 1) == count:
    #         break