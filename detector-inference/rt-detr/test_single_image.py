"""Copyright(c) 2023 lyuwenyu. All Rights Reserved."""

import torch
import torch.nn as nn
import torchvision.transforms as T

from PIL import Image, ImageDraw
from pathlib import Path
import sys

# ==================================================
# CONFIGURATION
# ==================================================

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / "configs/rtdetrv2_s_uvh26.yaml")
MODEL_PATH = str(Path(__file__).resolve().parents[1] / "weights/UVH-26-MV-RT-DETRv2-S.pth")

IMAGE_PATH = str(Path(__file__).resolve().parents[1] / "inputs/image-1.png")

DEVICE = "cpu"  # or "cpu"

# ==================================================
# RT-DETR IMPORTS
# ==================================================

RTDETR_ROOT = Path(__file__).resolve().parents[1] / "rt-detr-source" / "rtdetrv2_pytorch"

if str(RTDETR_ROOT) not in sys.path:
    sys.path.insert(0, str(RTDETR_ROOT))

from src.core import YAMLConfig


# ==================================================
# DRAW DETECTIONS
# ==================================================

def draw(images, labels, boxes, scores, threshold=0.6):

    for i, im in enumerate(images):

        drawer = ImageDraw.Draw(im)

        scr = scores[i]
        lab = labels[i][scr > threshold]
        box = boxes[i][scr > threshold]
        scrs = scores[i][scr > threshold]

        for j, b in enumerate(box):

            drawer.rectangle(list(b), outline="red", width=2)

            drawer.text(
                (b[0], b[1]),
                f"{lab[j].item()} {scrs[j].item():.2f}",
                fill="blue",
            )

        output_path = f"result_{i}.jpg"
        im.save(output_path)

        print(f"Saved: {output_path}")


# ==================================================
# MAIN
# ==================================================

def main():

    cfg = YAMLConfig(CONFIG_PATH, resume=MODEL_PATH)

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")

    if "ema" in checkpoint:
        state = checkpoint["ema"]["module"]
    else:
        state = checkpoint["model"]

    cfg.model.load_state_dict(state)

    class Model(nn.Module):

        def __init__(self):
            super().__init__()

            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):

            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)

            return outputs

    model = Model().to(DEVICE)
    model.eval()

    im_pil = Image.open(IMAGE_PATH).convert("RGB")

    w, h = im_pil.size

    orig_size = torch.tensor(
        [w, h],
        dtype=torch.int64
    )[None].to(DEVICE)

    transforms = T.Compose([
        T.Resize((640, 640)),
        T.ToTensor(),
    ])

    im_data = transforms(im_pil)[None].to(DEVICE)

    with torch.no_grad():

        output = model(im_data, orig_size)

        print(type(output))
        print(len(output))

        labels, boxes, scores = output

    draw(
        [im_pil],
        labels.cpu(),
        boxes.cpu(),
        scores.cpu()
    )


if __name__ == "__main__":
    main()