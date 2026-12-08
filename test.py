from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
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
    "question": "What command can be used to evaluate the accuracy of a quantized model using lm_eval with vLLM?",
    "retrieved_sources": [
        {
            "file_path": "data/raw/vllm-0.10.1/docs/features/quantization/int8.md",
            "first_character_index": 2439,
            "last_character_index": 4084,
        }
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
            "content": "You are a helpful assistant that answers questions based on the provided context."
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{retrieved_chunks}\n\n"
                f"Based on the context above, answer this question clearly and concisely:\n{question}"
            )
        }
    ]

    # Format with Qwen3's chat template (enable_thinking=False for direct factual answers)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )

    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=20000,
        temperature=0.6,
        top_p=0.95,
        top_k=20
    )

    # Decode only the newly generated tokens
    response = tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]) :], skip_special_tokens=True
    )
    return response


chunks = get_content(resource["retrieved_sources"])
print(answer_from_chunks(resource["retrieved_sources"], chunks))
