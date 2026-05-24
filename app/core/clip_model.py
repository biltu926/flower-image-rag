from transformers import CLIPProcessor, CLIPModel
from app.contants import DEVICE, MODEL

device = DEVICE

model = CLIPModel.from_pretrained(MODEL).to(device)


processor = CLIPProcessor.from_pretrained(
    MODEL,
    use_fast=False
)