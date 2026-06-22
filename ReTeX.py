from collections import OrderedDict
import argparse
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW, SGD
from tqdm import tqdm

from src.modeling import ImageEncoder
from src.heads import get_classification_head
from src.datasets.common import get_dataloader, maybe_dictionarize
from src.datasets.registry import get_dataset


DATASET_PRESETS = {
    8: ["Cars", "DTD", "EuroSAT", "GTSRB", "MNIST", "RESISC45", "SUN397", "SVHN"],
    14: [
        "Cars", "DTD", "EuroSAT", "GTSRB", "MNIST", "RESISC45", "SUN397", "SVHN",
        "CIFAR100", "STL10", "Flowers102", "OxfordIIITPet", "PCAM", "FER2013",
    ],
    20: [
        "Cars", "DTD", "EuroSAT", "GTSRB", "MNIST", "RESISC45", "SUN397", "SVHN",
        "CIFAR100", "STL10", "Flowers102", "OxfordIIITPet", "PCAM", "FER2013",
        "EMNIST", "CIFAR10", "Food101", "FashionMNIST", "RenderedSST2", "KMNIST",
    ],
    30: [
        "Cars", "DTD", "EuroSAT", "GTSRB", "MNIST", "RESISC45", "SUN397", "SVHN",
        "CIFAR100", "STL10", "Flowers102", "OxfordIIITPet", "PCAM", "FER2013",
        "EMNIST", "CIFAR10", "Food101", "FashionMNIST", "RenderedSST2", "KMNIST",
        "Vegetables", "Kvasir", "IntelImages", "Weather", "CatsDogs",
        "MangoLeafBD", "Beans", "Landscape", "Garbage", "Fruits360",
    ],
    50: [
        "Cars", "DTD", "EuroSAT", "GTSRB", "MNIST", "RESISC45", "SUN397", "SVHN",
        "CIFAR100", "STL10", "Flowers102", "OxfordIIITPet", "PCAM", "FER2013",
        "EMNIST", "CIFAR10", "Food101", "FashionMNIST", "RenderedSST2", "KMNIST",
        "Vegetables", "Kvasir", "IntelImages", "Weather", "CatsDogs",
        "MangoLeafBD", "Beans", "Landscape", "Garbage", "Fruits360",
        "PlantVillage", "OCT2017", "ASL_Alphabet", "AID", "CUB200_2011",
        "ObjectCategories_256", "Animals10", "EyePACS", "StanfordDogs", "MITIndoor67",
        "imagenette2_320", "caltech_101", "RAF_DB", "FGVC_Aircraft", "DeepWeeds",
        "Imagewoof", "NABirds", "Leafsnap", "AFHQ", "ArtBench10",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or evaluate ReTeX.")
    parser.add_argument("--mode", choices=["train", "test"], required=True)
    parser.add_argument("--model", type=str, default="ViT-B-32")
    parser.add_argument("--openclip_cachedir", type=str, default=os.path.expanduser("~/.cache/open_clip"))
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, required=True,
                        help="Directory containing finetuned checkpoints: <checkpoint-dir>/<model>/<Dataset>Val/nonlinear_finetuned.pt")
    parser.add_argument("--data-location", type=str, default=None,
                        help="Dataset root. Required for --mode test and for building classification heads.")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--head-dir", type=str, default=None,
                        help="Optional directory for cached zero-shot heads.")
    parser.add_argument("--retex-checkpoint", type=str, default=None,
                        help="Checkpoint path for test mode. Train mode writes here when provided.")
    parser.add_argument("--num-task", type=int, default=8, choices=sorted(DATASET_PRESETS))
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=None,
                        help="Task embedding dimension. Defaults to --num-task, e.g. 8 for the 8-task preset.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--max-eval-batches", type=int, default=None,
                        help="Optional evaluation batch limit for quick smoke tests.")

    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--warmup-length", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], default="adam")
    parser.add_argument("--l2-coeff", type=float, default=0.01)

    parser.add_argument("--n-samples", type=int, default=32)
    parser.add_argument("--bank-type", choices=["train", "val", "test"], default="train")
    parser.add_argument("--layer-idx", type=int, default=-1,
                        help="-1 or num_blocks uses final image feature; otherwise use the input to the selected block.")
    parser.add_argument("--svd-ratio", type=float, default=0.1)
    parser.add_argument("--score-temp", type=float, default=1.0)
    parser.add_argument("--memory-bank", type=str, default=None,
                        help="Optional path to load/save SVD memory bank.")

    args = parser.parse_args()
    if args.embed_dim is None:
        args.embed_dim = args.num_task
    return args


def require_args(args: argparse.Namespace) -> None:
    if args.mode == "test" and args.data_location is None:
        raise ValueError("--data-location is required for --mode test.")
    if args.mode == "test" and args.retex_checkpoint is None:
        raise ValueError("--retex-checkpoint is required for --mode test.")


def get_datasets(num_task: int) -> List[str]:
    return DATASET_PRESETS[num_task]


def sanitize_key(key: str) -> str:
    return key.replace(".", "_DOT_")


def sanitize_rank(rank: int, in_dim: int, n_dim: int) -> int:
    min_dim = min(in_dim, n_dim)
    return rank if min_dim > rank else max(1, min_dim // 2)


def load_finetuned_model(model: str, dataset: str, checkpoint_dir: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
    path = os.path.join(os.path.expanduser(checkpoint_dir), model, f"{dataset}Val", "nonlinear_finetuned.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing finetuned checkpoint: {path}")
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict):
        return ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    return ckpt.state_dict()


class ParamKeyMLP(nn.Module):
    def __init__(self, n_tasks: int, n_dim: int, embed_dim: int, param_ndim: int, r: int = 256) -> None:
        super().__init__()
        self.embedding = nn.Embedding(n_tasks, embed_dim)
        pe = torch.zeros(n_tasks, embed_dim)
        position = torch.arange(0, n_tasks).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))
        out_dim = n_dim * r if param_ndim in [2, 4] else n_dim
        self.mlp = nn.Linear(embed_dim, out_dim)

    def forward(self, task_idx: torch.Tensor) -> torch.Tensor:
        embedding = self.embedding(task_idx) + self.pe[:, task_idx.item(), :]
        return self.mlp(embedding)


class LayerWiseReTeX(nn.Module):
    def __init__(self, image_encoder: ImageEncoder, n_tasks: int, embed_dim: int, r: int = 256) -> None:
        super().__init__()
        self.n_tasks = n_tasks
        self.embed_dim = embed_dim
        self.r = r
        self.mlps = nn.ModuleDict()
        self.beta0 = nn.ParameterDict()

        for name, param in image_encoder.named_parameters():
            if "visual" not in name:
                continue
            if param.ndim == 0:
                in_dim, n_dim, final_r = 1, 1, r
            elif param.ndim == 1:
                in_dim, n_dim, final_r = param.shape[0], param.shape[0], r
            elif param.ndim == 2:
                in_dim, n_dim = param.shape
                final_r = sanitize_rank(r, in_dim, n_dim)
            elif param.ndim == 4:
                in_dim = param.shape[0]
                n_dim = param.shape[1:].numel()
                final_r = sanitize_rank(r, in_dim, n_dim)
            else:
                continue

            key = sanitize_key(name)
            self.mlps[key] = ParamKeyMLP(
                n_tasks=n_tasks,
                n_dim=in_dim if param.ndim in [2, 4] else n_dim,
                embed_dim=embed_dim,
                param_ndim=param.ndim,
                r=final_r,
            )
            self.beta0[key] = nn.Parameter(torch.zeros((final_r, n_dim) if param.ndim in [2, 4] else 1))

    def forward(self, task_idx: torch.Tensor, param_name: str) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.mlps[param_name](task_idx), self.beta0[param_name]


def get_transformed_params(beta_g: torch.Tensor, beta0: torch.Tensor, param: torch.Tensor, rank: int) -> torch.Tensor:
    if param.ndim in [0, 1]:
        return beta_g.squeeze(0) * beta0
    if param.ndim == 2:
        in_dim, n_dim = param.shape
        rr = sanitize_rank(rank, in_dim, n_dim)
        return beta_g.squeeze(0).view(in_dim, rr) @ beta0
    if param.ndim == 4:
        in_dim = param.shape[0]
        n_dim = param.shape[1:].numel()
        rr = sanitize_rank(rank, in_dim, n_dim)
        return (beta_g.squeeze(0).view(in_dim, rr) @ beta0).view(param.shape)
    raise NotImplementedError(f"Unsupported parameter ndim: {param.ndim}")


def cosine_lr(optimizer, base_lrs, warmup_length, steps):
    if not isinstance(base_lrs, list):
        base_lrs = [base_lrs for _ in optimizer.param_groups]

    def adjust(step):
        for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
            if step < warmup_length:
                lr = base_lr * (step + 1) / warmup_length
            else:
                e = step - warmup_length
                es = max(1, steps - warmup_length)
                lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr
            param_group["lr"] = lr

    return adjust


def build_merged_visual_weights(base_encoder: ImageEncoder, finetuned_sds: Dict[str, Dict[str, torch.Tensor]],
                                datasets: List[str]) -> Dict[str, torch.Tensor]:
    merged = {}
    for i, dataset in enumerate(datasets):
        for name in base_encoder.state_dict().keys():
            if "visual" not in name:
                continue
            if i == 0:
                merged[name] = finetuned_sds[dataset][name] / len(datasets)
            else:
                merged[name] += finetuned_sds[dataset][name] / len(datasets)
    return merged


def load_wa_state_into_encoder(base_encoder: ImageEncoder, pretrained_sd: Dict[str, torch.Tensor],
                               merged_visual: Dict[str, torch.Tensor]) -> None:
    state = OrderedDict()
    for name, tensor in pretrained_sd.items():
        state[name] = merged_visual[name] if "visual" in name else tensor
    base_encoder.load_state_dict(state, strict=False)


def checkpoint_path(args: argparse.Namespace) -> str:
    if args.retex_checkpoint is not None:
        return os.path.expanduser(args.retex_checkpoint)
    filename = (
        f"retex_lr{args.lr}_rank{args.rank}_epochs{args.epochs}_embed{args.embed_dim}_"
        f"{args.model}_nt{args.num_task}.pth"
    )
    return os.path.join(os.path.expanduser(args.output_dir), "checkpoints", filename)


def train_retex(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = get_datasets(args.num_task)
    base_encoder = ImageEncoder(args).to(device).eval()
    finetuned_sds = {ds: load_finetuned_model(args.model, ds, args.checkpoint_dir, device=device) for ds in datasets}
    merged_visual = build_merged_visual_weights(base_encoder, finetuned_sds, datasets)

    retex = LayerWiseReTeX(base_encoder, n_tasks=args.num_task, embed_dim=args.embed_dim, r=args.rank).to(device)
    if args.optimizer == "adam":
        optimizer = Adam(retex.parameters(), lr=args.lr, weight_decay=1e-4)
    elif args.optimizer == "adamw":
        optimizer = AdamW(retex.parameters(), lr=args.lr, weight_decay=1e-4)
    else:
        optimizer = SGD(retex.parameters(), lr=args.lr, momentum=0.9)

    visual_param_names = [name for name, _ in base_encoder.named_parameters() if "visual" in name]
    scheduler = cosine_lr(optimizer, args.lr, args.warmup_length, args.epochs * args.num_task * len(visual_param_names))

    save_path = checkpoint_path(args)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    step = 0
    for epoch in range(args.epochs):
        retex.train()
        epoch_l2 = 0.0
        epoch_loss = 0.0
        for task_idx, dataset in enumerate(datasets):
            scheduler(step)
            optimizer.zero_grad()
            task_idx_tensor = torch.tensor([task_idx], dtype=torch.long, device=device)
            preds = []
            targets = []

            for name, param in base_encoder.named_parameters():
                if "visual" not in name:
                    continue
                target = finetuned_sds[dataset][name] - merged_visual[name]
                beta_g, beta0 = retex(task_idx_tensor, sanitize_key(name))
                pred = get_transformed_params(beta_g, beta0, param, rank=args.rank)
                preds.append(pred.reshape(-1))
                targets.append(target.reshape(-1))
                step += 1

            l2_loss = torch.norm(torch.cat(preds) - torch.cat(targets))
            loss = args.l2_coeff * l2_loss
            loss.backward()
            optimizer.step()
            epoch_l2 += l2_loss.item()
            epoch_loss += loss.item()

        mean_l2 = epoch_l2 / args.num_task
        mean_loss = epoch_loss / args.num_task
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"[Epoch {epoch + 1}/{args.epochs}] train_l2={mean_l2:.6f} train_loss={mean_loss:.6f}")

    torch.save({
        "retex_state": retex.state_dict(),
        "model": args.model,
        "num_task": args.num_task,
        "rank": args.rank,
        "embed_dim": args.embed_dim,
        "datasets": datasets,
    }, save_path)
    print(f"[Info] Saved ReTeX checkpoint: {save_path}")


def load_retex(args: argparse.Namespace, base_encoder: ImageEncoder, device: torch.device) -> LayerWiseReTeX:
    ckpt = torch.load(os.path.expanduser(args.retex_checkpoint), map_location=device)
    state = ckpt["retex_state"] if isinstance(ckpt, dict) and "retex_state" in ckpt else ckpt
    retex = LayerWiseReTeX(base_encoder, n_tasks=args.num_task, embed_dim=args.embed_dim, r=args.rank).to(device).eval()
    missing, unexpected = retex.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[WARN] ReTeX load_state_dict missing={missing}, unexpected={unexpected}")
    return retex


def get_target_layer_name(layer_idx: int) -> str:
    return f"model.visual.transformer.resblocks.{layer_idx}"


def validate_layer_idx(encoder: ImageEncoder, layer_idx: int) -> None:
    n_blocks = len(encoder.model.visual.transformer.resblocks)
    if not 0 <= layer_idx <= n_blocks:
        raise ValueError(f"--layer-idx must be in [0,{n_blocks}] or -1, got {layer_idx}")


def compute_svd_subspace(features: torch.Tensor, svd_ratio: float) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = features.mean(dim=0)
    _, _, vt = torch.linalg.svd(features - mean, full_matrices=False)
    k = max(1, min(vt.shape[0], int(round(vt.shape[1] * svd_ratio))))
    return mean, vt[:k]


def residual_distance(z: torch.Tensor, mean: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    centered = z - mean
    residual = centered - (centered @ v.t()) @ v
    return torch.linalg.norm(residual, ord=2, dim=1)


def build_svd_memory_bank(args: argparse.Namespace, datasets: List[str], device: torch.device,
                          wa_encoder: ImageEncoder) -> Dict[str, Dict[str, Dict[str, torch.Tensor]]]:
    if args.memory_bank and os.path.exists(os.path.expanduser(args.memory_bank)):
        print(f"[Info] Loading memory bank: {args.memory_bank}")
        return torch.load(os.path.expanduser(args.memory_bank), map_location="cpu")

    n_blocks = len(wa_encoder.model.visual.transformer.resblocks)
    target_key = "final" if args.layer_idx == n_blocks else get_target_layer_name(args.layer_idx)
    memory_bank = {}

    for dataset_name in datasets:
        feats_buf = []
        hook = None
        if args.layer_idx < n_blocks:
            def hook_fn(module, inputs):
                feat = inputs[0].permute(1, 0, 2).mean(dim=1)
                feats_buf.append(F.normalize(feat, dim=-1).detach().cpu())
            hook = wa_encoder.model.visual.transformer.resblocks[args.layer_idx].register_forward_pre_hook(hook_fn)

        if args.bank_type == "train":
            routed_dataset_name, is_train = f"{dataset_name}Val", True
        elif args.bank_type == "val":
            routed_dataset_name, is_train = f"{dataset_name}Val", False
        else:
            routed_dataset_name, is_train = dataset_name, False

        dataset = get_dataset(routed_dataset_name, wa_encoder.val_preprocess, location=args.data_location,
                              batch_size=args.batch_size)
        loader = get_dataloader(dataset, is_train=is_train, args=args)
        n_samples = min(args.n_samples, args.batch_size * 2) if args.debug else max(args.n_samples, 1)

        with torch.no_grad():
            seen = 0
            for batch in tqdm(loader, desc=f"MB:{routed_dataset_name}", unit=f"b({args.batch_size})"):
                if seen >= n_samples:
                    break
                imgs = maybe_dictionarize(batch)["images"].to(device)
                if n_samples - seen < imgs.size(0):
                    imgs = imgs[: n_samples - seen]
                if args.layer_idx == n_blocks:
                    feats_buf.append(F.normalize(wa_encoder(imgs), dim=-1).detach().cpu())
                else:
                    _ = wa_encoder(imgs)
                seen += imgs.size(0)

        if hook is not None:
            hook.remove()
        features = torch.cat(feats_buf, dim=0)
        mean, v = compute_svd_subspace(features, args.svd_ratio)
        memory_bank[dataset_name] = {target_key: {"mean": mean, "V": v}}

    if args.memory_bank:
        path = os.path.expanduser(args.memory_bank)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(memory_bank, path)
        print(f"[Info] Saved memory bank: {path}")
    return memory_bank


def predict_task_ids(args: argparse.Namespace, device: torch.device, samples: torch.Tensor, wa_encoder: ImageEncoder,
                     datasets: List[str], memory_bank: Dict[str, Dict[str, Dict[str, torch.Tensor]]]) -> Tuple[torch.Tensor, torch.Tensor]:
    n_blocks = len(wa_encoder.model.visual.transformer.resblocks)
    target_key = "final" if args.layer_idx == n_blocks else get_target_layer_name(args.layer_idx)

    if args.layer_idx == n_blocks:
        with torch.no_grad():
            feat = F.normalize(wa_encoder(samples), dim=-1)
    else:
        feat_buf = {}
        def hook_fn(module, inputs):
            feat_buf["feat"] = F.normalize(inputs[0].permute(1, 0, 2).mean(dim=1), dim=-1)
        hook = wa_encoder.model.visual.transformer.resblocks[args.layer_idx].register_forward_pre_hook(hook_fn)
        with torch.no_grad():
            _ = wa_encoder(samples)
        hook.remove()
        feat = feat_buf["feat"]

    dists = torch.empty(samples.size(0), len(datasets), device=device)
    for idx, dataset_name in enumerate(datasets):
        bank = memory_bank[dataset_name][target_key]
        dists[:, idx] = residual_distance(feat, bank["mean"].to(device), bank["V"].to(device))
    return dists.argmin(dim=1), dists


def infer_batch_grouped(args: argparse.Namespace, device: torch.device, imgs: torch.Tensor, labels: torch.Tensor,
                        pred_task_ids: torch.Tensor, base_encoder: ImageEncoder, pretrained_sd: Dict[str, torch.Tensor],
                        merged_visual: Dict[str, torch.Tensor], retex: LayerWiseReTeX,
                        head: nn.Module) -> Tuple[int, int]:
    preds_all = torch.empty((imgs.size(0),), dtype=torch.long, device=device)
    unique_task_ids = pred_task_ids.unique(sorted=False)

    for task_id in unique_task_ids.tolist():
        mask = pred_task_ids == task_id
        task_tensor = torch.tensor([task_id], device=device, dtype=torch.long)
        final_sd = OrderedDict()
        for name, tensor in base_encoder.state_dict().items():
            if "visual" in name:
                key = sanitize_key(name)
                if key in retex.mlps:
                    beta_g, beta0 = retex(task_tensor, key)
                    final_sd[name] = merged_visual[name] + get_transformed_params(beta_g, beta0, tensor, args.rank)
                else:
                    final_sd[name] = merged_visual.get(name, tensor)
            else:
                final_sd[name] = pretrained_sd[name]
        base_encoder.load_state_dict(final_sd, strict=False)
        feats = base_encoder(imgs[mask])
        logits = head(feats / feats.norm(dim=-1, keepdim=True))
        preds_all[mask] = logits.argmax(dim=-1)

    return int((preds_all == labels).sum().item()), int(unique_task_ids.numel())


def test_retex(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device
    datasets = get_datasets(args.num_task)
    dataset_to_idx = {name: idx for idx, name in enumerate(datasets)}

    base_encoder = ImageEncoder(args).to(device).eval()
    pretrained_sd = base_encoder.state_dict()
    n_blocks = len(base_encoder.model.visual.transformer.resblocks)
    args.layer_idx = n_blocks if args.layer_idx == -1 else args.layer_idx
    validate_layer_idx(base_encoder, args.layer_idx)

    finetuned_sds = {ds: load_finetuned_model(args.model, ds, args.checkpoint_dir, device="cpu") for ds in datasets}
    merged_visual = {k: v.to(device) for k, v in build_merged_visual_weights(base_encoder, finetuned_sds, datasets).items()}
    del finetuned_sds
    load_wa_state_into_encoder(base_encoder, pretrained_sd, merged_visual)

    heads = {ds: get_classification_head(args, ds).to(device).eval() for ds in datasets}
    retex = load_retex(args, base_encoder, device)
    memory_bank = build_svd_memory_bank(args, datasets, device, base_encoder)

    label_accs = []
    task_accs = []
    for dataset_name in datasets:
        print(f"\n========== Evaluate {dataset_name}")
        dataset = get_dataset(dataset_name, base_encoder.val_preprocess, location=args.data_location,
                              batch_size=args.batch_size)
        loader = get_dataloader(dataset, is_train=False, args=args)
        gt_task_id = dataset_to_idx[dataset_name]
        correct = total = task_correct = task_total = recoveries = batches = 0

        with torch.no_grad():
            pbar = tqdm(loader, desc=dataset_name, unit=f"b({args.batch_size})")
            for batch_idx, batch in enumerate(pbar):
                if args.max_eval_batches is not None and batch_idx >= args.max_eval_batches:
                    break
                batch = maybe_dictionarize(batch)
                imgs = batch["images"].to(device)
                labels = batch["labels"].to(device)
                load_wa_state_into_encoder(base_encoder, pretrained_sd, merged_visual)
                pred_task_ids, _ = predict_task_ids(args, device, imgs, base_encoder, datasets, memory_bank)
                task_correct += int((pred_task_ids == gt_task_id).sum().item())
                task_total += imgs.size(0)
                batch_correct, num_recoveries = infer_batch_grouped(
                    args, device, imgs, labels, pred_task_ids, base_encoder,
                    pretrained_sd, merged_visual, retex, heads[dataset_name],
                )
                correct += batch_correct
                total += labels.size(0)
                recoveries += num_recoveries
                batches += 1
                pbar.set_postfix({
                    "task": f"{100 * task_correct / max(1, task_total):.2f}%",
                    "label": f"{100 * correct / max(1, total):.2f}%",
                }, refresh=False)

        label_acc = correct / max(1, total)
        task_acc = task_correct / max(1, task_total)
        avg_recoveries = recoveries / max(1, batches)
        label_accs.append(label_acc)
        task_accs.append(task_acc)
        print(f"[{dataset_name}] label_acc={label_acc * 100:.2f}% task_acc={task_acc * 100:.2f}% avg_recoveries={avg_recoveries:.2f}")

    print("\n=== label acc ===")
    for acc in label_accs:
        print(f"{acc:.4f}")
    print("=== task cls acc ===")
    for acc in task_accs:
        print(f"{acc:.4f}")


def main() -> None:
    args = parse_args()
    require_args(args)
    os.makedirs(os.path.expanduser(args.output_dir), exist_ok=True)
    if args.mode == "train":
        train_retex(args)
    else:
        test_retex(args)


if __name__ == "__main__":
    main()
