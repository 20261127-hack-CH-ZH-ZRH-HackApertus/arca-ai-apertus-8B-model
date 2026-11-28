"""Native Apertus generation with one active request per loaded replica."""
import threading


class NativeApertus:
    def __init__(self, config):
        import torch
        from transformers import Apertus1p5ForConditionalGeneration, AutoProcessor

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A CUDA GPU supporting BF16 is required.")
        options = {"local_files_only": True, "trust_remote_code": False}
        self.processor = AutoProcessor.from_pretrained(config.checkpoint, **options)
        self.model, info = Apertus1p5ForConditionalGeneration.from_pretrained(
            config.checkpoint, **options, use_safetensors=True, dtype=torch.bfloat16,
            device_map=config.device, output_loading_info=True)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
            if info.get(key):
                raise ValueError(f"Incompatible native weights ({key}).")
        if self.processor.tokenizer.image_token_id != self.model.config.image_token_id:
            raise ValueError("Image token mismatch between model and processor.")
        self.model.eval().requires_grad_(False)

    def prepare(self, chat):
        inputs = self.processor.apply_chat_template(
            chat.messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
            processor_kwargs={"images_kwargs": {"size": {"min_pixels": 16384, "max_pixels": 262144}}})
        if inputs["input_ids"].shape[-1] + chat.max_tokens > 8192:
            raise ValueError("The message and requested completion exceed the server context budget.")
        return inputs.to(self.model.device)

    def generate(self, chat, inputs):
        import torch
        from transformers import StoppingCriteria, TextIteratorStreamer

        cancelled = threading.Event()

        class Cancelled(StoppingCriteria):
            def __call__(self, *args, **kwargs):
                return cancelled.is_set()

        streamer = TextIteratorStreamer(self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
        error = []
        ending = []

        def run():
            try:
                with torch.inference_mode():
                    options = {"do_sample": chat.temperature > 0}
                    if chat.temperature > 0:
                        options["temperature"] = chat.temperature
                    seq = self.model.generate(**inputs, **options, streamer=streamer,
                                              max_new_tokens=chat.max_tokens, stopping_criteria=[Cancelled()])
                    new_tokens = seq.shape[-1] - inputs["input_ids"].shape[-1]
                    ending.append("length" if new_tokens == chat.max_tokens else "stop")
            except Exception as exc:
                error.append(exc)
                streamer.end()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            for text in streamer:
                if text:
                    yield text, None
            thread.join()
            if error:
                raise RuntimeError("Native model generation failed.") from error[0]
            yield "", ending[0]
        finally:
            cancelled.set()
            thread.join()
