"""
Core logic for MCM (Maximum Concept Matching) zero-shot OOD detection with CLIP.

MCM score for image x:
  logits = CLIP_similarity(x, text_prompts) / temperature
  score  = max(softmax(logits))

Higher score → more ID-like. Lower score → more OOD-like.
"""

import torch
import torch.nn.functional as F
import open_clip
from tqdm import tqdm


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

PROMPT_TEMPLATE = "a photo of a {}"


def load_clip_model(model_name: str = "ViT-B-32", pretrained: str = "openai",
                    device: str = "cuda") -> tuple:
    """Load CLIP model and preprocessing transforms via open_clip."""
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    return model, preprocess, tokenizer


@torch.no_grad()
def encode_text_prompts(model, tokenizer, class_names: list[str],
                        template: str, device: str) -> torch.Tensor:
    """Encode class name text prompts and return L2-normalized embeddings."""
    texts = [template.format(c) for c in class_names]
    tokens = tokenizer(texts).to(device)
    text_features = model.encode_text(tokens)
    text_features = F.normalize(text_features, dim=-1)
    return text_features  # (num_classes, embed_dim)


@torch.no_grad()
def compute_mcm_scores(model, dataloader, text_features: torch.Tensor,
                       temperature: float, device: str) -> torch.Tensor:
    """
    Compute MCM scores for all images in dataloader.

    Returns a 1-D tensor of scores, one per image.
    Score = max(softmax(cosine_similarity / temperature)).
    """
    all_scores = []
    for images, _ in tqdm(dataloader, desc="  computing scores", leave=False):
        images = images.to(device)
        image_features = model.encode_image(images)
        image_features = F.normalize(image_features, dim=-1)

        # cosine similarity as logits: (batch, num_classes)
        logits = (image_features @ text_features.T) / temperature
        scores = F.softmax(logits, dim=-1).max(dim=-1).values
        all_scores.append(scores.cpu())

    return torch.cat(all_scores)  # (N,)
