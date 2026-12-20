"""Text-generation client backed by a Hugging Face causal language model."""

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from .utils import error_handler


class LLM:
    """Load and use a language model to answer questions with context."""

    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B", name_max_context: str = "max_position_embeddings") -> None:
        """Load the tokenizer and causal language model."""
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(model_name)
        if not hasattr(self.config, name_max_context):
            raise ValueError(f"Config for model {model_name} does not have attribute {name_max_context}")
        self.max_context = (getattr(self.config, name_max_context))

    @error_handler
    def generate(self, prompt: str, ressources: str) -> str:
        """Generate a context-grounded answer for the supplied prompt."""
        base_prompt = (
            "You are a helpful assistant "
            "that answers questions based on the provided context."
            "if you don't found the answer in context say"
            "'I cannot find this information in the provided context.'"
        )
        prompt = f"Context:\n{ressources}\n" f"Question:\n{prompt}"
        messages = [
            {"role": "system", "content": base_prompt},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        inputs = self.tokenizer([text], return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=32768)
        outputs = outputs[0][len(inputs.input_ids[0]):].tolist()
        result = self.tokenizer.decode(outputs, skip_special_tokens=True)
        return result if isinstance(result, str) else "".join(result)
