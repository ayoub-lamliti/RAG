from transformers import AutoModelForCausalLM, AutoTokenizer


class LLM:
    def __init__(self, model_name="Qwen/Qwen3-0.6B") -> None:
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model: AutoModelForCausalLM = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto"
        )

    def generate(self, prompt: str, ressources: list[str]):
        messages = [{"role": "user", "content": prompt, "ressources": ressources}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(**model_inputs, max_new_tokens=32768)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()