import argparse
from pathlib import Path

from image_text_scorer import ImageTextScorer

parser = argparse.ArgumentParser()
parser.add_argument('image', type=Path)
args = parser.parse_args()

root = Path(__file__).resolve().parent
scorer = ImageTextScorer(
    base_model="Qwen/Qwen3-VL-2B-Instruct",
    adapter_path=root / "LlamaFactory/saves/Qwen3-VL-2B-Instruct/lora/X1000e1-step3000",
)
texts = ["画面中有人", "画面中有自行车", "画面中有建筑", "照片拍摄于星期一"]
scores = scorer.predict(
    args.image,
    texts,
    image_batch_size=2, 
    texts_per_image=1,
)
for text, score in zip(texts, scores, strict=True):
    print(f"{score:2d}  {text}")

