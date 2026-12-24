"""Text-generation client backed by a Hugging Face causal language model."""

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from .utils import error_handler, read_file
from .model import MinimalSource
from pathlib import Path


class LLM:
    """Load and use a language model to answer questions with context."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        name_max_context: str = "max_position_embeddings",
    ) -> None:
        """Load the tokenizer and causal language model."""
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(model_name)
        if not hasattr(self.config, name_max_context):
            raise ValueError(
                f"Config for model {model_name} does"
                f" not have attribute {name_max_context}"
            )
        self.max_context = max((
            getattr(self.config, name_max_context, 30000)) - 10000, 0)

    @error_handler
    def get_content(
        self,
        resources: list[MinimalSource],
        prompt: str,
        max_context: int,
    ) -> str:
        """Read and concatenate the text ranges referenced by sources."""
        context: str = ""
        max_context -= len(self.tokenizer.encode(prompt))
        for r in resources:
            path = Path(r.file_path)
            if not path.is_file():
                continue
            text = read_file(path)[
                r.first_character_index: r.last_character_index + 1
            ]
            length_tokens = len(self.tokenizer.encode(text))
            if length_tokens <= max_context:
                context += text + "\n\n"
                max_context -= length_tokens
        return f"Context:\n{context}\n" f"Question:\n{prompt}"

    @error_handler
    def generate(self, prompt: str, resources: list[MinimalSource]) -> str:
        """Generate a context-grounded answer for the supplied prompt."""
        base_prompt = (
            "You are a helpful assistant "
            "that answers questions based on the provided context. "
            "If you don't find the answer in context say "
            "'I cannot find this information in the provided context.'"
        )
        max_context = self.max_context
        max_context -= len(self.tokenizer.encode(base_prompt))
        prompt = self.get_content(resources, prompt, max_context)
        messages = [
            {"role": "system", "content": base_prompt},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        inputs = self.tokenizer(text, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=1000)
        output = outputs[0][len(inputs.input_ids[0]):].tolist()
        result = self.tokenizer.decode(output, skip_special_tokens=True)
        return result if isinstance(result, str) else "".join(result)
