from transformers import AutoModelForCausalLM, AutoTokenizer
from rag.model import MinimalSource
from pathlib import Path


def get_content(resources: list[MinimalSource]):
    return "\n".join(
        [
            Path(r["file_path"]).read_text(encoding="utf-8")[
                r["first_character_index"] : r["last_character_index"]
            ]
            for r in resources
        ]
    )


resource = {
    "question": "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?",
    "retrieved_sources": [
        {
            "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
            "first_character_index": 4637,
            "last_character_index": 6484,
        },
        {
            "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
            "first_character_index": 3089,
            "last_character_index": 5013,
        },
        {
            "file_path": "data/raw/vllm-0.10.1/vllm/plugins/lora_resolvers/README.md",
            "first_character_index": 0,
            "last_character_index": 830,
        },
        {
            "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
            "first_character_index": 6100,
            "last_character_index": 8082,
        },
        {
            "file_path": "data/raw/vllm-0.10.1/examples/others/tensorize_vllm_model.py",
            "first_character_index": 3588,
            "last_character_index": 5563,
        },
        {
            "file_path": "data/raw/vllm-0.10.1/tests/entrypoints/openai/test_lora_adapters.py",
            "first_character_index": 6637,
            "last_character_index": 8341,
        },
        {
            "file_path": "data/raw/vllm-0.10.1/examples/others/tensorize_vllm_model.py",
            "first_character_index": 0,
            "last_character_index": 1975,
        },
        {
            "file_path": "data/raw/vllm-0.10.1/tests/entrypoints/openai/test_lora_adapters.py",
            "first_character_index": 5066,
            "last_character_index": 6897,
        },
        {
            "file_path": "data/raw/vllm-0.10.1/docs/models/extensions/tensorizer.md",
            "first_character_index": 0,
            "last_character_index": 1857,
        },
        {
            "file_path": "data/raw/vllm-0.10.1/tests/tpu/lora/test_lora.py",
            "first_character_index": 1610,
            "last_character_index": 3525,
        },
    ],
}


model_name = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype="auto", device_map="auto"
)


def answer_from_chunks(question: str, retrieved_chunks: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that answers questions based on the provided context."
                "if you don't found the answer in context say"
                "'I cannot find this information in the provided context.'"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{retrieved_chunks}\n"
                f"Question:\n{question}"
            ),
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )

    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs, max_new_tokens=512, temperature=0.6, top_p=0.95, top_k=20
    )

    # Decode only the newly generated tokens
    response = tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]) :], skip_special_tokens=True
    )
    return response


chunks = get_content(resource["retrieved_sources"])
print(answer_from_chunks(resource["question"], chunks))
