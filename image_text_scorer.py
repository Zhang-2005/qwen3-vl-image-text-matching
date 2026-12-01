from pathlib import Path

import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


class ImageTextScorer:
    def __init__(
        self,
        base_model: str | Path = "Qwen/Qwen3-VL-2B-Instruct",
        adapter_path: str | Path | None = None,
        device: str | None = None,
    ):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            base_model, dtype="auto", device_map=device,
        )
        self.uses_adapter = adapter_path is not None
        if self.uses_adapter:
            model = PeftModel.from_pretrained(model, str(adapter_path))
        self.model = model.eval()
        self.processor = AutoProcessor.from_pretrained(base_model)
        tokenizer = self.processor.tokenizer
        tokenizer.padding_side = "left"
        self.newline, = tokenizer.encode("\n", add_special_tokens=False)
        self.label_tokens = {
            tuple(tokenizer.encode(str(label), add_special_tokens=False)): label
            for label in (1, 0, -1)
        }
        self.eos = tokenizer.eos_token_id

    @torch.inference_mode()
    def predict(
        self, image_path: str | Path, texts: list[str], *,
        image_batch_size: int = 1, texts_per_image: int = 1,
    ) -> list[int]:
        for name, value in (("image_batch_size", image_batch_size), ("texts_per_image", texts_per_image)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} 应为正整数")
        if not isinstance(texts, list):
            raise TypeError("texts 应为字符串列表")
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"texts[{index}] 应为非空字符串")
        if not texts:
            return []
        path = Path(image_path).expanduser().resolve(strict=True)
        image = {"type": "image", "image": str(path)}
        images, _, _ = process_vision_info(
            [{"role": "user", "content": [image]}],
            image_patch_size=16, return_video_kwargs=True, return_video_metadata=True,
        )
        scores = []
        batch_capacity = image_batch_size * texts_per_image
        for start in range(0, len(texts), batch_capacity):
            batch = texts[start:start + batch_capacity]
            groups = [batch[i:i + texts_per_image] for i in range(0, len(batch), texts_per_image)]
            scores.extend(self._predict_batch(image, images, groups))
        return scores

    def _predict_batch(self, image, images, groups):
        prompts = []
        for group in groups:
            question = group[0]
            if len(group) > 1:
                numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(group, start=1))
                question = ("依次判断下列每条描述：符合输出1，无法判断输出0，不符合输出-1。"
                            "每行只输出一个分数，顺序与描述一致。\n" + numbered)
            messages = [{"role": "user", "content": [image, {"type": "text", "text": question}]}]
            prompts.append(self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            ))

        inputs = self.processor(
            text=prompts, images=images * len(groups), padding=True,
            do_resize=False, return_tensors="pt",
        ).to(self.model.device)
        prompt_length = inputs.input_ids.shape[1]

        def allowed_tokens(batch_id, token_ids):
            generated = token_ids[prompt_length:].tolist()
            if self.eos in generated:
                return [self.eos]  
            remaining = len(groups[batch_id])
            prefix = []
            for token in generated:
                if token == self.newline:
                    remaining -= 1
                    prefix.clear()
                else:
                    prefix.append(token)
            prefix = tuple(prefix)
            if prefix in self.label_tokens:
                return [self.eos if remaining == 1 else self.newline]
            return [seq[len(prefix)] for seq in self.label_tokens if seq[:len(prefix)] == prefix]

        result = self.model.generate(
            **inputs, do_sample=False, num_beams=1,
            max_new_tokens=max(map(len, groups)) * (max(map(len, self.label_tokens)) + 1),
            prefix_allowed_tokens_fn=allowed_tokens, eos_token_id=self.eos,
        )
        scores = []
        for group, row in zip(groups, result[:, prompt_length:].tolist(), strict=True):
            labels = []
            tokens = []
            for token in row:
                if token in (self.eos, self.newline):
                    labels.append(self.label_tokens[tuple(tokens)])
                    tokens.clear()
                    if token == self.eos:
                        break
                else:
                    tokens.append(token)
            if len(labels) != len(group):
                raise RuntimeError(f"预期 {len(group)} 个分数，实际返回 {len(labels)} 个")
            scores.extend(labels)
        return scores
