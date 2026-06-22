import os
import torch
from tqdm import tqdm

import open_clip

from src.datasets.templates import get_templates
from src.datasets.registry import get_dataset

from src.modeling import ClassificationHead, ImageEncoder

DEFAULT_HEAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs", "heads")


def _head_paths(args, dataset):
    head_root = getattr(args, "head_dir", None)
    if head_root is None:
        head_root = os.path.join(getattr(args, "output_dir", DEFAULT_HEAD_DIR), "heads")
    head_root = os.path.expanduser(head_root)
    return [os.path.join(head_root, args.model, f"head_{dataset}.pt")]


def build_classification_head(model, dataset_name, template, data_location, device):
    template = get_templates(dataset_name)

    logit_scale = model.logit_scale
    dataset = get_dataset(
        dataset_name,
        None,
        location=data_location
    )
    model.eval()
    model.to(device)

    print('Building classification head.')
    with torch.no_grad():
        zeroshot_weights = []
        for classname in tqdm(dataset.classnames):
            texts = []
            for t in template:
                texts.append(t(classname))
            texts = open_clip.tokenize(texts).to(device) # tokenize
            embeddings = model.encode_text(texts) # embed with text encoder
            embeddings /= embeddings.norm(dim=-1, keepdim=True)

            embeddings = embeddings.mean(dim=0, keepdim=True)
            embeddings /= embeddings.norm()

            zeroshot_weights.append(embeddings)

        zeroshot_weights = torch.stack(zeroshot_weights, dim=0).to(device)
        zeroshot_weights = torch.transpose(zeroshot_weights, 0, 2)

        zeroshot_weights *= logit_scale.exp()
        
        zeroshot_weights = zeroshot_weights.squeeze().float()
        zeroshot_weights = torch.transpose(zeroshot_weights, 0, 1)

    classification_head = ClassificationHead(normalize=True, weights=zeroshot_weights)

    return classification_head


def get_classification_head(args, dataset):
    candidates = _head_paths(args, dataset)
    for filename in candidates:
        if os.path.exists(filename):
            print(f'Classification head for {args.model} on {dataset} exists at {filename}')
            return ClassificationHead.load(filename)

    print(f'Did not find classification head for {args.model} on {dataset}, building one from scratch.')
    model = ImageEncoder(args, keep_lang=True).model
    template = get_templates(dataset)
    classification_head = build_classification_head(model, dataset, template, args.data_location, args.device)

    save_errors = []
    for filename in candidates:
        try:
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            classification_head.save(filename)
            print(f'Saved classification head to {filename}')
            break
        except Exception as e:
            save_errors.append((filename, e))
    else:
        for filename, e in save_errors:
            print(f'[WARN] Failed to save classification head at {filename}: {e}')

    return classification_head

def get_original_classification_head(args):
    head_root = getattr(args, "head_dir", None)
    if head_root is None:
        head_root = os.path.join(getattr(args, "output_dir", DEFAULT_HEAD_DIR), "heads")
    filename = os.path.join(os.path.expanduser(head_root), args.model, f'head_{args.dataset_name}.pt')
    if not os.path.exists(filename):
        classification_head = get_classification_head(args, args.dataset_name)
        classification_head.save(filename)
    print(f'Classification head for {args.model} on {args.dataset_name} exists at {filename}')
    return ClassificationHead.load(filename)
