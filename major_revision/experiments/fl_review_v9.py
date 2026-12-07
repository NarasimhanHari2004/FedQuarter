# Reviewer response, recovered v8. Original v6 evidence is unchanged.
# v9 = v8 + int8 wire codec (build_runner_v9.py); float32/float16 paths are unchanged.
"""Follow-up FL runner (v6): fixed-work options, validation-only tuning, and
batched image transforms. Historical benchmark results are not pooled.

FedAvg, FedProx, SCAFFOLD, DGC, Fixed-K, PRIOR (pFedBreD-NS-MEG), FedDST,
and the supplied gap-aware proposed method; fixed_topk_ef is an extra ablation.
Datasets: MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100; models: MLP, ConvNet,
LeNet-5, VGG-11 with GroupNorm. See ALL_METHODS.md for variant definitions.

DGC uses one synchronous minibatch gradient per round (not local epochs).
PRIOR uses --prior_local_steps sampled minibatches, each with --prior_prox_steps.
FedDST uses sparse models with uniform layer densities and masked aggregation.
These independently implemented variants are not numerical reproductions of
the original authors' experiments. No new benchmark superiority is claimed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import struct
import time
import uuid
from pathlib import Path

# Set before importing/initializing CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, Subset
from tensor_batches import DataLoader, ImageData
from torch.nn.utils import parameters_to_vector, vector_to_parameters

VERSION = "review-recovered-v9.0-int8"
METHODS = ("fedavg", "fedprox", "scaffold", "dgc", "fixed_topk", "prior", "feddst", "proposed", "fixed_topk_ef", "scheduled_topk_ef")
REQUESTED_METHODS = METHODS[:8]
METHOD_DETAILS = {
    "fedavg": "Sample-weighted FedAvg; full local SGD epochs",
    "fedprox": "FedProx; lambda*||w-global||^2 convention",
    "scaffold": "SCAFFOLD option II; uniform client aggregation",
    "dgc": "DGC non-Nesterov minibatch-gradient variant; layer Top-K, clipping, warmup, momentum masking; dense FL downlink",
    "fixed_topk": "Fixed-K / global Top-K model delta, without error feedback",
    "fixed_topk_ef": "Fixed-K with error feedback and proximal local training (ablation)",
    "prior": "PRIOR / pFedBreD-NS-MEG; personalized proximal solves and memorized mean-shift prior",
    "feddst": "FedDST variant; uniform layer density, random initial mask, cosine readjustment, masked sparse-model average",
    "scheduled_topk_ef": "Ruan two-level schedule on proximal local deltas with EF, fixed midpoint; adaptation, not original SGD reproduction",
    "proposed": "Supplied decreasing gap-aware retention; error feedback and gap-weighted aggregation",
}
HEADER = struct.Struct("<4sBBHQQ")


class MLP(nn.Module):
    def __init__(self, num_classes=10, input_channels=1, input_size=28):
        super().__init__()
        self.fc1 = nn.Linear(input_channels * input_size * input_size, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x.flatten(1))))))


class ConvNet(nn.Module):
    def __init__(self, num_classes=10, input_channels=1, input_size=28):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * (input_size // 4) ** 2, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


class LeNet5(nn.Module):
    def __init__(self, num_classes=10, input_channels=1, input_size=28):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.pool = nn.AvgPool2d(2)
        self.fc1 = nn.Linear(16 * ((input_size // 2 - 4) // 2) ** 2, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x.flatten(1))))))


class VGG11(nn.Module):
    def __init__(self, num_classes=10, input_channels=3, input_size=32):
        super().__init__()
        if input_size < 32:
            raise ValueError("Five VGG pooling stages require input_size >= 32.")
        layers = []
        for width in [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]:
            if width == "M":
                layers.append(nn.MaxPool2d(2))
            else:
                layers.extend([nn.Conv2d(input_channels, width, 3, padding=1),
                               nn.GroupNorm(32, width), nn.ReLU(inplace=True)])
                input_channels = width
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.classifier(self.avgpool(self.features(x)).flatten(1))


def get_model(name, classes, channels, size):
    return {"mlp": MLP, "convnet": ConvNet, "lenet": LeNet5, "vgg": VGG11}[name](
        classes, channels, size)


class SyntheticCheckData(Dataset):
    """Only for software smoke checks. Random labels are NOT research evidence."""
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.data = torch.randn(n, 1, 28, 28, generator=g)
        self.targets = torch.arange(n) % 10

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.data[i], self.targets[i]


class CachedGrayData(Dataset):
    """Exact float32 ToTensor/Normalize for unaugmented MNIST-family images."""
    def __init__(self, source, mean, std):
        self.data = source.data.unsqueeze(1).to(torch.float32).div(255)
        self.data.sub_(mean[0]).div_(std[0])
        self.targets = torch.as_tensor(source.targets, dtype=torch.long)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.data[i], self.targets[i]


def load_data(args):
    if args.dataset == "synthetic_check":
        return (SyntheticCheckData(120, 700), SyntheticCheckData(120, 700),
                SyntheticCheckData(40, 701), 10, 1, 28)
    from torchvision import datasets, transforms as T
    spec = {
        "mnist": (datasets.MNIST, (0.1307,), (0.3081,), 10, 1, 28),
        "fmnist": (datasets.FashionMNIST, (0.5,), (0.5,), 10, 1, 28),
        "cifar10": (datasets.CIFAR10, (0.4914, 0.4822, 0.4465),
                    (0.2023, 0.1994, 0.2010), 10, 3, 32),
        "cifar100": (datasets.CIFAR100, (0.5071, 0.4867, 0.4408),
                     (0.2675, 0.2565, 0.2761), 100, 3, 32),
    }
    cls, mean, std, classes, channels, size = spec[args.dataset]
    augment = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()] if channels == 3 else []
    train_tf = T.Compose(augment + [T.ToTensor(), T.Normalize(mean, std)])
    eval_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train = cls(args.data_dir, train=True, download=True, transform=train_tf)
    # Holdouts use evaluation transforms, never random training augmentation.
    heldout = cls(args.data_dir, train=True, download=True, transform=eval_tf)
    test = cls(args.data_dir, train=False, download=True, transform=eval_tf)
    if args.tensor_batches:
        train = ImageData(train, mean, std, augment=channels == 3)
        heldout = ImageData(heldout, mean, std)
        test = ImageData(test, mean, std)
    elif getattr(args, "cache_data", False):
        if channels != 1:
            raise ValueError("--cache_data supports unaugmented MNIST/Fashion-MNIST only.")
        train = CachedGrayData(train, mean, std)
        heldout = train
        test = CachedGrayData(test, mean, std)
    return train, heldout, test, classes, channels, size


def partition_indices(labels, clients, alpha, seed):
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    partitions = [[] for _ in range(clients)]
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        raw = rng.dirichlet([alpha] * clients) * len(indices)
        counts = np.floor(raw).astype(int)
        remainder = len(indices) - int(counts.sum())
        counts[np.argsort(-(raw - counts), kind="stable")[:remainder]] += 1
        offset = 0
        for i, count in enumerate(counts):
            partitions[i].extend(indices[offset:offset + count].tolist())
            offset += count
    if any(not p for p in partitions):
        raise ValueError("Empty Dirichlet client. Adjust alpha/client count; no silent repartition.")
    return partitions


def split_clients(partitions, fraction, seed):
    train, holdout = [], []
    for i, indices in enumerate(partitions):
        order = np.random.default_rng(np.random.SeedSequence([seed, i, 311])).permutation(indices)
        n = int(len(order) * fraction)
        holdout.append(order[:n].tolist())
        train.append(order[n:].tolist())
    return train, holdout


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def local_seed(seed, round_number, client_id):
    return int(np.random.SeedSequence([seed, round_number, client_id, 917]).generate_state(1)[0])


def flat_model(model):
    return parameters_to_vector(model.parameters()).detach().clone()


def load_vector(model, vector):
    # Clone avoids aliasing the server vector while optimizing client parameters.
    vector_to_parameters(vector.detach().clone(), model.parameters())


def tensor_gap(delta, sizes):
    return sum(part.norm().item() for part in delta.split(sizes))


def retention(gap, gamma, k0, kmin):
    if not math.isfinite(gap) or gap < 0:
        raise FloatingPointError("Invalid gap.")
    return max(kmin, k0 * math.exp(-gamma * gap))


def topk_compress(vector, ratio):
    if not torch.isfinite(vector).all():
        raise FloatingPointError("Nonfinite update before compression.")
    count = int(ratio * vector.numel())
    if not 1 <= count <= vector.numel():
        raise ValueError("Retention must select between one and d coordinates.")
    magnitudes = vector.abs()
    if count == vector.numel():
        positions = torch.arange(count, device=vector.device)
    else:
        threshold = torch.topk(magnitudes, count, sorted=False).values.min()
        above = torch.where(magnitudes > threshold)[0]
        ties = torch.where(magnitudes == threshold)[0]
        positions = torch.cat([above, ties[:count - above.numel()]]).sort().values
    compressed = torch.zeros_like(vector)
    compressed[positions] = vector[positions]
    return compressed, vector - compressed, positions


def stable_weights(counts, gaps=None):
    n = torch.as_tensor(counts, dtype=torch.float64)
    if not torch.isfinite(n).all() or torch.any(n <= 0):
        raise ValueError("Aggregation counts must be positive and finite.")
    logits = n.log()
    if gaps is not None:
        g = torch.as_tensor(gaps, dtype=torch.float64)
        if g.shape != n.shape or not torch.isfinite(g).all() or torch.any(g < 0):
            raise ValueError("Invalid aggregation gaps.")
        logits -= g
    return torch.softmax(logits, dim=0)


def encode_packet(vector, positions=None, gap=None):
    """24-byte header, optional 8-byte gap; float32 values and uint32 indices."""
    if vector.dtype != torch.float32 or vector.numel() >= 2**32:
        raise ValueError("Codec requires float32 and dimension < 2^32.")
    array = vector.detach().cpu().numpy()
    kind = 1 if positions is None else 2
    if positions is None:
        payload, count = array.astype("<f4", copy=False).tobytes(), len(array)
    else:
        idx = positions.detach().cpu().numpy().astype("<u4")
        count = len(idx)
        payload = idx.tobytes() + array[idx].astype("<f4", copy=False).tobytes()
    return (HEADER.pack(b"FLP4", kind, int(gap is not None), 0, len(array), count)
            + (struct.pack("<d", gap) if gap is not None else b"") + payload)


def decode_packet(packet, device):
    magic, kind, has_gap, reserved, dim, count = HEADER.unpack_from(packet)
    if magic != b"FLP4" or kind not in (1, 2) or has_gap not in (0, 1) or reserved:
        raise ValueError("Invalid packet header.")
    offset = HEADER.size + 8 * has_gap
    if count > dim or len(packet) != offset + count * (4 if kind == 1 else 8):
        raise ValueError("Invalid packet length.")
    gap = struct.unpack_from("<d", packet, HEADER.size)[0] if has_gap else None
    if kind == 1:
        if dim != count:
            raise ValueError("Invalid dense dimensions.")
        array = np.frombuffer(packet, dtype="<f4", count=count, offset=offset).copy()
    else:
        idx = np.frombuffer(packet, dtype="<u4", count=count, offset=offset)
        if np.any(idx >= dim) or len(np.unique(idx)) != count:
            raise ValueError("Invalid sparse indices.")
        values = np.frombuffer(packet, dtype="<f4", count=count, offset=offset + 4 * count)
        array = np.zeros(dim, dtype=np.float32)
        array[idx] = values
    return torch.from_numpy(array).to(device), gap


def local_train(model, global_vector, loader, args, control=None, client_control=None):
    load_vector(model, global_vector)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.0)
    # Local optimizer has no persistent momentum/scheduler state by construction.
    use_prox = args.method in ("fedprox", "fixed_topk_ef", "scheduled_topk_ef", "proposed")
    offset = 0
    references = []
    for p in model.parameters():
        references.append(global_vector[offset:offset+p.numel()].view_as(p))
        offset += p.numel()
    steps = 0
    for _ in range(args.local_epochs):
        for x, y in loader:
            x, y = x.to(global_vector.device), y.to(global_vector.device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            if use_prox and args.proximal_coef:
                loss = loss + args.proximal_coef * sum(
                    (p-ref).square().sum() for p, ref in zip(model.parameters(), references))
            record=None
            if getattr(args,"trace",False):
                record={"round":args.trace_round,"client":args.trace_client,"step":steps,
                        "loss":float(loss.detach()) if torch.isfinite(loss) else "nonfinite",
                        "parameter_l2":float(flat_model(model).double().norm()),
                        "parameter_maxabs":float(flat_model(model).abs().max())}
                TRACE.append(record)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite local loss.")
            loss.backward()
            if record is not None:
                record["gradient_l2"]=float(torch.cat([p.grad.flatten() for p in model.parameters()]).double().norm())
            if control is not None:
                correction = control - client_control
                offset = 0
                for p in model.parameters():
                    p.grad.add_(correction[offset:offset+p.numel()].view_as(p))
                    offset += p.numel()
            optimizer.step()
            steps += 1
    delta = flat_model(model) - global_vector
    if not torch.isfinite(delta).all():
        raise FloatingPointError("Nonfinite local update.")
    return delta, steps


def canonical_method(value):
    key = value.lower().replace("-", "").replace("_", "")
    aliases = {"fedavg": "fedavg", "fedprox": "fedprox", "scaffold": "scaffold",
               "dgc": "dgc", "fixedk": "fixed_topk", "fixedtopk": "fixed_topk",
               "fixedtopkef": "fixed_topk_ef", "scheduledtopkef": "scheduled_topk_ef", "prior": "prior", "feddst": "feddst",
               "proposed": "proposed"}
    if key not in aliases:
        raise argparse.ArgumentTypeError(f"Unknown method: {value}")
    return aliases[key]


def layer_layout(model):
    """Mask matrix/kernel weights; keep biases and normalization scales dense."""
    result, offset = [], 0
    for name, p in model.named_parameters():
        result.append((offset, offset + p.numel(), p.ndim >= 2, name))
        offset += p.numel()
    return result


def largest_indices(values, count):
    """Exact magnitude ordering with lower-index tie breaking."""
    if count <= 0:
        return torch.empty(0, dtype=torch.long, device=values.device)
    return torch.argsort(values.abs(), descending=True, stable=True)[:count]


def sparse_mask_from_packet(packet, device):
    """Recover FedDST topology from transmitted positions, including zero values."""
    vector, _ = decode_packet(packet, device)  # validate the complete packet first
    _, kind, has_gap, _, dim, count = HEADER.unpack_from(packet)
    mask = torch.ones(dim, dtype=torch.bool, device=device)
    if kind == 2:
        idx = np.frombuffer(packet, dtype="<u4", count=count,
                            offset=HEADER.size + 8 * has_gap).astype(np.int64)
        mask.zero_()
        mask[torch.from_numpy(idx).to(device)] = True
    return vector, mask


def initial_dst_mask(vector, layout, sparsity):
    mask = torch.ones_like(vector, dtype=torch.bool)
    for start, end, prunable, _ in layout:
        if prunable:
            keep = max(1, int((1 - sparsity) * (end - start)))
            mask[start:end] = False
            mask[start + torch.randperm(end-start, device=vector.device)[:keep]] = True
    return mask


def dst_readjust(vector, mask, dense_gradient, layout, prune_fraction):
    """Prune active weights; grow using PRE-MASK dense gradients at inactive slots."""
    vector, mask = vector.clone(), mask.clone()
    grown = 0
    for start, end, prunable, _ in layout:
        if not prunable:
            continue
        local = mask[start:end]
        active = local.nonzero(as_tuple=True)[0]
        remove = min(active.numel(), int(active.numel() * prune_fraction))
        if not remove:
            continue
        # Removing the smallest absolute active weights, ties by lower index.
        ordered = torch.argsort(vector[start:end][active].abs(), stable=True)
        local[active[ordered[:remove]]] = False
        candidates = (~local).nonzero(as_tuple=True)[0]
        chosen = candidates[largest_indices(dense_gradient[start:end][candidates], remove)]
        local[chosen] = True
        vector[start:end][chosen] = 0.0
        grown += remove
    vector.mul_(mask)
    return vector, mask, grown


def feddst_local(model, global_vector, server_mask, loader, args, layout, round_index):
    mask = server_mask.clone()
    load_vector(model, global_vector * mask)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    steps, regrown = 0, 0
    # Readjustment occurs once at the specified local epoch, on scheduled rounds.
    end_round = max(1, int(math.ceil(args.dst_stop_fraction * args.comm_rounds)))
    fraction = (args.dst_prune_fraction * .5 *
                (1 + math.cos(math.pi * round_index / end_round))
                if round_index < end_round else 0.0)
    for epoch in range(args.local_epochs):
        for x, y in loader:
            x, y = x.to(global_vector.device), y.to(global_vector.device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite FedDST loss.")
            loss.backward()
            for p, (start, end, _, _) in zip(model.parameters(), layout):
                p.grad.mul_(mask[start:end].view_as(p))
            optimizer.step()
            with torch.no_grad():
                for p, (start, end, _, _) in zip(model.parameters(), layout):
                    p.mul_(mask[start:end].view_as(p))
            steps += 1
        if (epoch + 1 == min(args.dst_adjust_epoch, args.local_epochs)
                and round_index % args.dst_adjust_interval == 0 and fraction > 0):
            # Dense autograd at zero-valued inactive weights supplies regrowth scores.
            # This additional backward pass is explicitly counted as compute.
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            dense_gradient = parameters_to_vector([p.grad for p in model.parameters()]).detach()
            vector, mask, grown = dst_readjust(flat_model(model), mask, dense_gradient,
                                              layout, fraction)
            load_vector(model, vector)
            regrown += grown
    return flat_model(model), mask, steps, regrown, int(fraction > 0 and
                                                     round_index % args.dst_adjust_interval == 0)


def feddst_aggregate(vectors, masks, counts, layout, sparsity):
    """FedDST masked average, followed by layer-wise magnitude sparsification."""
    numerator, denominator = torch.zeros_like(vectors[0]), torch.zeros_like(vectors[0])
    for vector, mask, count in zip(vectors, masks, counts):
        numerator.add_(vector * mask, alpha=float(count))
        denominator.add_(mask.to(numerator.dtype), alpha=float(count))
    average = numerator / denominator.clamp_min(1)
    mask = denominator > 0
    for start, end, prunable, _ in layout:
        if prunable:
            keep = max(1, int((1 - sparsity) * (end - start)))
            candidates = mask[start:end].nonzero(as_tuple=True)[0]
            chosen = candidates[largest_indices(average[start:end][candidates], keep)]
            mask[start:end] = False
            mask[start + chosen] = True
    average.mul_(mask)
    return average, mask


def dgc_schedule(args, round_index):
    if args.dgc_warmup_rounds > 1 and round_index < args.dgc_warmup_rounds:
        progress = round_index / (args.dgc_warmup_rounds - 1)
        start = max(args.k0, args.dgc_warmup_retention)
        ratio = start * (args.k0 / start) ** progress
        lr = args.lr * (args.dgc_warmup_lr_factor +
                        (1 - args.dgc_warmup_lr_factor) * progress)
        return ratio, lr
    return args.k0, args.lr


def dgc_compress(gradient, momentum, residual, sizes, ratio, momentum_factor):
    """Non-Nesterov DGC memory, exact layer Top-K, and momentum factor masking."""
    momentum = momentum_factor * momentum + gradient
    if ratio >= 1:
        # Dense SGD warmup: retain momentum; flush any accumulated sparse residual.
        return momentum + residual, momentum, torch.zeros_like(residual), None
    accumulated = residual + momentum
    positions, offset = [], 0
    for size in sizes:
        keep = max(1, int(ratio * size))
        positions.append(largest_indices(accumulated[offset:offset+size], keep) + offset)
        offset += size
    positions = torch.cat(positions)
    transmitted = torch.zeros_like(accumulated)
    transmitted[positions] = accumulated[positions]
    accumulated[positions] = 0
    momentum[positions] = 0
    return transmitted, momentum, accumulated, positions


def dgc_local(model, vector, loader, args, old_momentum, residual, sizes,
              round_index, active_count):
    """One synchronous minibatch-gradient step per communication round."""
    load_vector(model, vector)
    model.train()
    x, y = next(iter(loader))
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x.to(vector.device)), y.to(vector.device))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite DGC loss.")
    loss.backward()
    # Each gradient contributes 1/N to the SUM at the server, as in DGC Alg. 3.
    gradient = parameters_to_vector([p.grad for p in model.parameters()]).detach() / active_count
    threshold = args.dgc_clip_norm / math.sqrt(active_count)
    norm = float(gradient.norm())
    if threshold > 0 and norm > threshold:
        gradient.mul_(threshold / norm)
    ratio, learning_rate = dgc_schedule(args, round_index)
    compressed, momentum, residual, positions = dgc_compress(
        gradient, old_momentum, residual, sizes, ratio, args.dgc_momentum)
    return -learning_rate * compressed, momentum, residual, positions, ratio, learning_rate


def prior_local(model, global_vector, loader, args, previous_local, personalized):
    """PRIOR / pFedBreD-NS-MEG, independent implementation of the published variant.

    s = w - eta*(w_last - theta); theta approximately minimizes
    f_i(theta) + lambda/2 ||theta-s||^2; w <- w-lr*lambda*(s-theta).
    Each outer step samples one batch; inner steps reuse that batch.
    """
    local = global_vector.clone()
    load_vector(model, local)
    model.train()
    iterator = iter(loader)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.prior_personal_lr)
    for _ in range(args.prior_local_steps):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y = next(iterator)
        x, y = x.to(local.device), y.to(local.device)
        center = local - args.prior_eta * (previous_local - personalized)
        offset, references = 0, []
        for p in model.parameters():
            references.append(center[offset:offset+p.numel()].view_as(p))
            offset += p.numel()
        for _ in range(args.prior_prox_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y) + .5 * args.prior_lambda * sum(
                (p-ref).square().sum() for p, ref in zip(model.parameters(), references))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PRIOR loss.")
            loss.backward()
            optimizer.step()
        personalized = flat_model(model)
        local = local - args.lr * args.prior_lambda * (center - personalized)
        load_vector(model, local)
    return local-global_vector, local, personalized, args.prior_local_steps * args.prior_prox_steps


def to_device_tree(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device_tree(v, device) for k, v in value.items()}
    return value




def evaluate(model, vector, dataset, batch_size=128):
    load_vector(model, vector)
    model.eval()
    correct, total = 0, 0
    # Separate loader generator prevents evaluation from advancing training RNG.
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        for x, y in loader:
            prediction = model(x.to(vector.device)).argmax(1).cpu()
            correct += (prediction == y).sum().item()
            total += y.numel()
    return correct / total if total else None


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def atomic_save(path, value, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        if binary:
            with temporary.open("wb") as stream:
                torch.save(cpu_tree(value), stream)
                stream.flush()
                os.fsync(stream.fileno())
        else:
            with temporary.open("w") as stream:
                json.dump(value, stream, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def capture_rng(selection_rng):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "selection": selection_rng.bit_generator.state, "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state, selection_rng):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    selection_rng.bit_generator.state = state["selection"]
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate(args):
    if args.local_steps < 0 or (args.local_steps and args.local_epochs != 1):
        raise ValueError("Fixed steps require local_epochs=1 and nonnegative local_steps.")
    if args.method == "scheduled_topk_ef" and args.k0 > 2/3:
        raise ValueError("Scheduled high retention must be at most one.")
    for name in ("num_clients", "comm_rounds", "local_epochs", "batch_size", "runs",
                 "checkpoint_every", "eval_every", "threads", "prior_local_steps",
                 "prior_prox_steps", "dst_adjust_interval", "dst_adjust_epoch"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive.")
    if args.seed < 0 or not math.isfinite(args.alpha) or args.alpha <= 0:
        raise ValueError("Use nonnegative seed and finite positive alpha.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if not math.isfinite(args.proximal_coef) or args.proximal_coef < 0:
        raise ValueError("Proximal coefficient must be finite and nonnegative.")
    if not 0 < args.kmin <= args.k0 <= 1:
        raise ValueError("Require 0 < kmin <= k0 <= 1.")
    if not 0 < args.participation <= 1 or not 0 <= args.client_test_split < 1:
        raise ValueError("Invalid participation or client holdout fraction.")
    if args.method in ("scaffold", "dgc") and args.aggregation not in ("auto", "uniform"):
        raise ValueError("SCAFFOLD and minibatch DGC require uniform aggregation (auto selects it).")
    if args.method == "feddst" and args.aggregation not in ("auto", "sample"):
        raise ValueError("FedDST uses a sample-weighted masked average.")
    for name in ("sparsity", "dst_prune_fraction", "dst_stop_fraction", "dgc_momentum",
                 "dgc_warmup_retention", "dgc_warmup_lr_factor", "prior_beta"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0,1].")
    if args.sparsity >= 1 or args.dst_stop_fraction <= 0 or args.dgc_momentum >= 1:
        raise ValueError("Require sparsity<1, dst_stop_fraction>0 and dgc_momentum<1.")
    if args.dgc_warmup_rounds < 0 or args.dgc_warmup_lr_factor <= 0:
        raise ValueError("Invalid DGC warmup.")
    for name in ("prior_lambda", "prior_personal_lr", "prior_eta", "dgc_clip_norm"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if args.prior_lambda <= 0 or args.prior_personal_lr <= 0 or args.prior_beta <= 0:
        raise ValueError("PRIOR lambda, personal learning rate and beta must be positive.")
    if args.aggregation == "gap" and args.method != "proposed":
        raise ValueError("Gap aggregation is exposed only for the proposed-method ablation.")
    if args.wire_precision == "int8" or args.uplink_int8:
        if args.method != "fedavg":
            raise ValueError("The int8 codec is defined for dense FedAvg exchanges only.")
        if not 1 <= args.int8_bucket <= 65535:
            raise ValueError("int8_bucket must be in [1, 65535].")
    if args.wire_precision == "int8" and args.participation < 1:
        raise ValueError("Two-way int8 needs every client to track the broadcast reference (full participation).")


def run_one(args, seed, data=None, stop_after_round=None):
    """stop_after_round is for restart testing; it never marks a run completed."""
    args = copy.copy(args)
    validate(args)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    train, heldout, test, classes, channels, size = data or load_data(args)
    model = get_model(args.model, classes, channels, size).to(device)
    if list(model.buffers()):
        raise ValueError("This vector protocol supports models without persistent buffers only.")
    global_vector = flat_model(model)
    sizes = [p.numel() for p in model.parameters()]
    layout = layer_layout(model)
    dim = global_vector.numel()
    if int(args.kmin * dim) < 1:
        raise ValueError("kmin selects no coordinates; increase kmin.")
    parts = partition_indices(train.targets, args.num_clients, args.alpha, seed)
    train_ids, holdout_ids = split_clients(parts, args.client_test_split, seed)
    counts = [len(v) for v in train_ids]
    import torchvision
    # Hash dataset contents and partitions; changing cached data creates a new run.
    dataset_hasher = hashlib.sha256()
    for dataset in (train, test):
        for attribute in ("data", "targets"):
            array = np.ascontiguousarray(np.asarray(getattr(dataset, attribute)))
            dataset_hasher.update(str((array.shape, str(array.dtype))).encode())
            dataset_hasher.update(memoryview(array).cast("B"))
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ignored = {"checkpoint_dir", "data_dir", "no_resume", "runs", "seed"}
    config = {k: v for k, v in vars(args).items() if k not in ignored}
    metadata = {
        "version": VERSION, "source_sha256": source_hash, "config": config, "seed": seed,
        "batch_pipeline_sha256": hashlib.sha256(Path(__file__).with_name("tensor_batches.py").read_bytes()).hexdigest(),
        "training_sampler": "uniform full minibatches with replacement" if args.local_steps and args.tensor_batches else "epoch shuffle",
        "official_test_evaluated": not args.validation_only,
        "method_definition": METHOD_DETAILS[args.method],
        "round_unit": ("one synchronous minibatch-gradient update" if args.method == "dgc"
                       else "sampled-batch proximal inner/outer updates" if args.method == "prior"
                       else "local epochs followed by server aggregation"),
        "literature_reproduction_claim": False,
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "python": platform.python_version(), "device": str(device),
        "device_name": torch.cuda.get_device_name() if device.type == "cuda" else platform.machine(),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "parameter_count": dim, "parameter_sizes": sizes, "dataset_sha256": dataset_hasher.hexdigest(),
        "partition_sha256": digest({"train": train_ids, "holdout": holdout_ids}),
        "proximal_convention": "lambda * squared_l2", "gap": "sum_parameter_tensor_l2",
        "payload_scope": "encoded application bytes; no network or transport measurement",
        "validation_data": "synthetic_check is software-only" if args.dataset == "synthetic_check" else None,
    }
    if args.wire_precision == "int8" or args.uplink_int8:
        metadata["wire_codec"] = INT8_NOTE
    identity = digest(metadata)
    root = Path(args.checkpoint_dir) / f"{args.method}_{args.dataset}_{args.model}_{identity[:16]}"
    if args.no_resume:
        # Fresh attempts never overwrite, reuse, or delete an older attempt.
        root = root.with_name(root.name + "_fresh_" + uuid.uuid4().hex[:10])
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".run.lock"
    with lock_path.open("a") as lock:
        # Cross-process exclusion; released on process death. Linux/macOS runner.
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        final_path, checkpoint_path = root / "result.json", root / "checkpoint.pt"
        if final_path.exists():
            result = json.loads(final_path.read_text())
            if result["identity"] != identity:
                raise RuntimeError("Result identity mismatch.")
            print(f"Completed run reused: {root}", flush=True)
            return result
        atomic_save(root / "manifest.json", {**metadata, "identity": identity,
                                            "train_indices": train_ids, "holdout_indices": holdout_ids})
        state = {
            "identity": identity, "metadata": metadata, "round_next": 0,
            "global": global_vector, "residuals": {}, "client_controls": {},
            "control": torch.zeros_like(global_vector) if args.method == "scaffold" else None,
            "gamma": 0.0, "history": [], "setup": {},
            "ref": torch.zeros_like(global_vector) if args.wire_precision == "int8" else None,
            "dgc_momentum": {}, "dst_masks": {}, "server_mask": None, "down_masks": {},
            "prior_initial": global_vector.clone() if args.method == "prior" else None,
            "prior_last": {}, "prior_personalized": {},
        }
        if args.method == "feddst":
            state["server_mask"] = initial_dst_mask(global_vector, layout, args.sparsity)
            state["global"] = global_vector * state["server_mask"]
        selection_rng = np.random.default_rng(seed)
        if checkpoint_path.exists():
            # Load only self-produced trusted checkpoints. RNG tensors stay on CPU.
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if state["identity"] != identity:
                raise RuntimeError("Checkpoint identity mismatch.")
            for field in ("global", "control", "residuals", "client_controls", "dgc_momentum",
                          "server_mask", "dst_masks", "prior_initial", "prior_last", "prior_personalized", "ref"):
                state[field] = to_device_tree(state[field], device)
            restore_rng(state["rng"], selection_rng)
            print(f"Resuming next round {state['round_next'] + 1}: {root}", flush=True)
        else:
            started = time.perf_counter()
            if args.method == "proposed":
                initial_rng = capture_rng(selection_rng)
                gaps, probe_steps = [], 0
                active_count=max(1,int(args.participation*args.num_clients))
                probe_clients=(list(range(args.num_clients)) if args.calibration=="all" or active_count==args.num_clients
                               else copy.deepcopy(selection_rng).choice(args.num_clients,active_count,replace=False).tolist())
                for i in probe_clients:
                    args.trace_round,args.trace_client=0,i
                    seed_all(local_seed(seed, 0, i))
                    loader = DataLoader(Subset(train, train_ids[i]), batch_size=args.batch_size,
                                        shuffle=True, num_workers=0, max_steps=args.local_steps,
                                        generator=torch.Generator().manual_seed(local_seed(seed, 0, i)))
                    delta, steps = local_train(model, state["global"], loader, args)
                    gaps.append(tensor_gap(delta, sizes))
                    probe_steps += steps
                maximum = max(gaps)
                state["gamma"] = math.log(args.k0 / args.kmin) / maximum if maximum > 0 else 0.0
                # Protocol: dense models to K clients, one float64 gap back,
                # followed by 8-byte gamma to K clients; gap message header 24B.
                state["setup"] = {
                    "calibration_gaps": gaps, "optimizer_steps": probe_steps,
                    "upload_bytes": len(probe_clients) * (HEADER.size + 8), "clients": probe_clients, "mode": args.calibration,
                    "download_bytes": len(probe_clients) * (len(encode_packet(state["global"])) + 8),
                    "traffic_scope": "modeled calibration application payload; gamma is bare float64",
                    "elapsed_seconds": time.perf_counter() - started,
                }
                restore_rng(initial_rng, selection_rng)
            else:
                state["setup"] = {"optimizer_steps": 0, "upload_bytes": 0, "download_bytes": 0,
                                  "elapsed_seconds": 0.0}
            state["rng"] = capture_rng(selection_rng)
            atomic_save(checkpoint_path, state, binary=True)

        base_lr = args.lr
        base_personal_lr = args.prior_personal_lr
        for t in range(state["round_next"], args.comm_rounds):
            factor = (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi*t/(args.schedule_horizon or args.comm_rounds)))
                      if args.lr_schedule == "cosine" else 1.0)
            args.lr = base_lr * factor
            args.prior_personal_lr = base_personal_lr * factor
            started = time.perf_counter()
            active_count = max(1, int(args.participation * args.num_clients))
            active = (list(range(args.num_clients)) if active_count == args.num_clients
                      else selection_rng.choice(args.num_clients, active_count, replace=False).tolist())
            global_vector = state["global"]
            down_positions = (state["server_mask"].nonzero(as_tuple=True)[0]
                              if args.method == "feddst" else None)
            if args.wire_precision == "int8":
                # Error-compensated delta broadcast against the reference every client tracks.
                down_packet = encode_int8(global_vector - state["ref"], args.int8_bucket)
                delta_down, _ = decode_exchange(down_packet, device)
                state["ref"] = state["ref"] + delta_down
                downloaded = state["ref"]
            else:
                down_packet = encode_exchange(global_vector, down_positions, precision=args.wire_precision)
                # Decode the actual payload used for the simulated local download.
                downloaded, _ = decode_exchange(down_packet, device)
            downloaded_mask = (sparse_mask_from_packet(down_packet, device)[1]
                               if args.method == "feddst" else None)
            downloaded_control = None
            per_client_download = len(down_packet)
            if args.method == "scaffold":
                control_packet = encode_packet(state["control"])
                downloaded_control, _ = decode_packet(control_packet, device)
                per_client_download += len(control_packet)
            updates, gaps, client_records, dc_list, received_masks = [], [], [], [], []
            upload_bytes = 0
            for i in active:
                args.trace_round,args.trace_client=t+1,i
                if args.method=="feddst" and args.cached_masks:
                    known=state["down_masks"].get(i)
                    actual_down=encode_masked(global_vector,state["server_mask"],known)
                    downloaded,downloaded_mask=decode_masked(actual_down,device,known)
                    state["down_masks"][i]=downloaded_mask.clone()
                    per_client_download=len(actual_down)
                seed_all(local_seed(seed, t + 1, i))
                loader = DataLoader(Subset(train, train_ids[i]), batch_size=args.batch_size,
                                    shuffle=True, num_workers=0, max_steps=1 if args.method == "dgc" else args.local_steps,
                                    generator=torch.Generator().manual_seed(local_seed(seed, t + 1, i)))
                old_ci = state["client_controls"].get(i, torch.zeros_like(global_vector))
                extra = {}
                ratio, positions, residual = 1.0, None, None
                if args.method == "dgc":
                    zero = torch.zeros_like(global_vector)
                    transmitted, momentum, residual, positions, ratio, dgc_lr = dgc_local(
                        model, downloaded, loader, args, state["dgc_momentum"].get(i, zero),
                        state["residuals"].get(i, zero), sizes, t, len(active))
                    state["dgc_momentum"][i], state["residuals"][i] = momentum, residual
                    delta, steps = transmitted, 1
                    extra = {"effective_lr": dgc_lr, "gradient_average_factor": 1/len(active)}
                elif args.method == "feddst":
                    transmitted, client_mask, steps, grown, extra_backward = feddst_local(
                        model, downloaded, downloaded_mask, loader, args, layout, t)
                    positions = client_mask.nonzero(as_tuple=True)[0]
                    ratio = positions.numel() / dim
                    delta = transmitted - downloaded
                    state["dst_masks"][i] = client_mask
                    extra = {"regrown_coordinates": grown, "extra_backward_passes": extra_backward}
                elif args.method == "prior":
                    delta, local, personal, steps = prior_local(
                        model, downloaded, loader, args,
                        state["prior_last"].get(i, state["prior_initial"]),
                        state["prior_personalized"].get(i, state["prior_initial"]))
                    state["prior_last"][i], state["prior_personalized"][i] = local, personal
                    transmitted = delta
                    extra = {"outer_steps": args.prior_local_steps,
                             "personalized_drift_l2": float((personal-local).norm())}
                else:
                    delta, steps = local_train(model, downloaded, loader, args,
                                              downloaded_control, old_ci)
                    transmitted = delta
                gap = tensor_gap(delta, sizes)
                gaps.append(gap)
                if args.method in ("fixed_topk", "fixed_topk_ef", "scheduled_topk_ef", "proposed"):
                    ratio = (retention(gap, state["gamma"], args.k0, args.kmin)
                             if args.method == "proposed" else args.k0)
                    if args.method == "scheduled_topk_ef":
                        ratio = args.k0 * (0.5 if .25 <= t/args.comm_rounds < .75 else 1.5)
                    raw = delta
                    if args.method in ("fixed_topk_ef", "scheduled_topk_ef", "proposed") and not args.no_error_feedback:
                        raw = raw + state["residuals"].get(i, torch.zeros_like(delta))
                    transmitted, residual, positions = topk_compress(raw, ratio)
                    if args.method in ("fixed_topk_ef", "scheduled_topk_ef", "proposed") and not args.no_error_feedback:
                        state["residuals"][i] = residual
                if not torch.isfinite(transmitted).all():
                    raise FloatingPointError("Nonfinite transmitted update/model.")
                if args.method=="feddst" and args.cached_masks:
                    packet=encode_masked(transmitted,client_mask,downloaded_mask)
                    update,received_mask=decode_masked(packet,device,downloaded_mask)
                    received_gap=None
                elif args.uplink_int8 or args.wire_precision=="int8":
                    quant_rng=torch.Generator().manual_seed(local_seed(seed, t + 1, i) ^ 0x51A7)
                    packet=encode_int8(transmitted,args.int8_bucket,quant_rng)
                    update,received_gap=decode_exchange(packet,device)
                else:
                    packet=encode_exchange(transmitted,positions,gap if args.method=="proposed" else None,args.wire_precision)
                    update,received_gap=decode_exchange(packet,device)
                if received_gap is not None:
                    gaps[-1] = received_gap
                updates.append(update)
                if args.method == "feddst":
                    received_masks.append(received_mask if args.cached_masks else sparse_mask_from_packet(packet, device)[1])
                client_bytes = len(packet)
                if args.method == "scaffold":
                    new_ci = old_ci - state["control"] - delta / (args.lr * steps)
                    dc_packet = encode_packet(new_ci - old_ci)
                    dc, _ = decode_packet(dc_packet, device)
                    state["client_controls"][i] = new_ci
                    dc_list.append(dc)
                    client_bytes += len(dc_packet)
                upload_bytes += client_bytes
                client_records.append({
                    "client": i, "train_samples": counts[i], "local_steps": steps, **extra,
                    "training_backward_passes": steps + extra.get("extra_backward_passes", 0),
                    "training_example_uses": args.batch_size * (steps + extra.get("extra_backward_passes", 0)) if args.local_steps or args.method in ("prior","dgc") else None,
                    "gap": gap, "nominal_retention": ratio,
                    "selected_coordinates": dim if positions is None else positions.numel(),
                    "nonzero_coordinates": int(torch.count_nonzero(transmitted)),
                    "residual_l2": (float(state["residuals"][i].norm())
                                    if i in state["residuals"] else 0.0),
                    "upload_bytes": client_bytes, "download_bytes": per_client_download,
                })
            active_counts = [counts[i] for i in active]
            mode = args.aggregation
            if mode == "auto":
                mode = ("gap" if args.method == "proposed" else "uniform"
                        if args.method in ("scaffold", "dgc") else "sample")
            weights = (stable_weights([1] * len(active)) if mode == "uniform"
                       else stable_weights(active_counts, [args.temperature*g for g in gaps] if mode == "gap" else None))
            if args.method == "feddst":
                state["global"], state["server_mask"] = feddst_aggregate(
                    updates, received_masks, active_counts, layout, args.sparsity)
                for record in client_records:
                    record["aggregation_weight"] = None  # coordinate-dependent denominators
            else:
                aggregate = torch.zeros_like(global_vector)
                for w, update, record in zip(weights.tolist(), updates, client_records):
                    # DGC gradients already include their 1/N factor before compression.
                    coefficient = 1.0 if args.method == "dgc" else w
                    aggregate.add_(update, alpha=coefficient)
                    record["aggregation_weight"] = coefficient
                beta = args.prior_beta if args.method == "prior" else 1.0
                state["global"] = (global_vector + beta * aggregate if args.wire_precision == "int8"
                                   else downloaded + beta * aggregate)
            if not torch.isfinite(state["global"]).all():
                raise FloatingPointError("Nonfinite global model.")
            if args.method == "scaffold":
                for dc in dc_list:
                    state["control"].add_(dc, alpha=1.0 / args.num_clients)
            evaluated = (t + 1) % args.eval_every == 0 or t + 1 == args.comm_rounds
            accuracy = evaluate(model, state["global"], test) if evaluated and not args.validation_only else None
            if evaluated and args.client_test_split > 0 and (args.validation_only or t+1==args.comm_rounds):
                client_acc = [evaluate(model, state["global"], Subset(heldout, ids))
                              if ids else None for ids in holdout_ids]
            else:
                client_acc = None
            personal_acc = None
            if args.method == "prior" and evaluated and args.client_test_split > 0:
                personal_acc = [evaluate(model, state["prior_personalized"][i], Subset(heldout, ids))
                                if ids and i in state["prior_personalized"] else None
                                for i, ids in enumerate(holdout_ids)]
            state["history"].append({
                "round": t + 1, "active_clients": active, "test_accuracy": accuracy,
                "learning_rate": args.lr,
                "client_holdout_accuracy": client_acc, "client_holdout_sizes": list(map(len, holdout_ids)),
                "personalized_holdout_accuracy": personal_acc,
                "personalized_clients_trained": sorted(state["prior_personalized"]),
                "upload_bytes": upload_bytes, "download_bytes": sum(c["download_bytes"] for c in client_records),
                "clients": client_records, "elapsed_seconds": time.perf_counter() - started,
            })
            state["round_next"] = t + 1
            state["rng"] = capture_rng(selection_rng)
            last = t + 1 == args.comm_rounds
            stopping = stop_after_round is not None and t + 1 >= stop_after_round
            if (t + 1) % args.checkpoint_every == 0 or last or stopping:
                # Checkpoint is authoritative; log snapshots are regenerated from it on resume.
                atomic_save(checkpoint_path, state, binary=True)
                atomic_save(root / "rounds.json", state["history"])
            print(f"Round {t+1}/{args.comm_rounds} | accuracy={accuracy} | "
                  f"uplink={upload_bytes/2**20:.3f} MiB | downlink="
                  f"{sum(c['download_bytes'] for c in client_records)/2**20:.3f} MiB", flush=True)
            if stopping and not last:
                return {"completed": False, "directory": str(root.resolve()), "round": t + 1}

        # Retain final model/checkpoint even if the process dies before publishing the result.
        history = state["history"]
        accuracy = history[-1]["test_accuracy"]
        result = {
            "completed": True, "identity": identity, "seed": seed, "metadata": metadata,
            "directory": str(root.resolve()), "test_accuracy": accuracy, "gamma": state["gamma"],
            "rounds": len(history), "setup": state["setup"],
            "training_upload_bytes": sum(r["upload_bytes"] for r in history),
            "training_download_bytes": sum(r["download_bytes"] for r in history),
            "training_elapsed_seconds": sum(r["elapsed_seconds"] for r in history),
            "client_holdout_accuracy": history[-1]["client_holdout_accuracy"],
            "personalized_holdout_accuracy": history[-1]["personalized_holdout_accuracy"],
            "personalized_clients_trained": history[-1]["personalized_clients_trained"],
            "personalized_evaluation_note": ("Only trained clients with disjoint holdout data are evaluated; null means unmeasured."
                                            if args.method == "prior" else None),
        }
        result["total_application_bytes"] = (
            result["training_upload_bytes"] + result["training_download_bytes"]
            + state["setup"]["upload_bytes"] + state["setup"]["download_bytes"])
        atomic_save(root / "rounds.json", history)
        # Compact terminal vector is independent of mutable resume memory.
        temporary=root/"final_model.tmp.npz"
        np.savez_compressed(temporary,global_vector=state["global"].detach().cpu().numpy(),
                            identity=np.array(identity))
        os.replace(temporary,root/"final_model.npz")
        atomic_save(final_path, result)
        return result


# Reviewer-revision additions: actual half-precision wire and cached bitsets.
TRACE = []
class WideMLP(nn.Module):
    def __init__(self, classes, channels, size):
        super().__init__()
        self.layers = nn.Sequential(nn.Flatten(), nn.Linear(channels*size*size,1024),
                                    nn.ReLU(),nn.Linear(1024,1024),nn.ReLU(),nn.Linear(1024,classes))
    def forward(self,x): return self.layers(x)

def encode_exchange(vector, positions=None, gap=None, precision="float32"):
    if precision=="float32" or positions is not None:
        return encode_packet(vector,positions,gap)
    if gap is not None: raise ValueError("FP16 gap packets are not used by this protocol")
    with np.errstate(over="raise",invalid="raise"):
        data=vector.detach().cpu().numpy().astype("<f2")
    if not np.isfinite(data).all(): raise FloatingPointError("Nonfinite float16 packet")
    return HEADER.pack(b"FP16",1,0,0,len(data),len(data))+data.tobytes()

INT8_NOTE = ("int8: blockwise symmetric linear quantization, one float32 scale (max|x|/127) per block of int8_bucket values; "
             "uplink stochastic rounding seeded per run seed, round and client; two-way mode sends the error-compensated "
             "change of the server model against a reference every client tracks (deterministic rounding)")

def encode_int8(vector, bucket, generator=None):
    x=vector.detach().to("cpu",torch.float32).contiguous().view(-1)
    if not torch.isfinite(x).all(): raise FloatingPointError("Nonfinite int8 packet input")
    dim=x.numel(); blocks=(dim+bucket-1)//bucket
    padded=torch.zeros(blocks*bucket,dtype=torch.float32); padded[:dim]=x; padded=padded.view(blocks,bucket)
    scale=padded.abs().amax(dim=1)/127.0
    y=padded/torch.where(scale>0,scale,torch.ones_like(scale))[:,None]
    q=torch.round(y) if generator is None else torch.floor(y+torch.rand(y.shape,generator=generator))
    q=q.clamp_(-127,127).to(torch.int8).view(-1)[:dim]
    return (HEADER.pack(b"INT8",1,int(generator is not None),bucket,dim,blocks)
            +scale.numpy().astype("<f4").tobytes()+q.numpy().tobytes())

def decode_int8(packet,device):
    magic,kind,stochastic,bucket,dim,blocks=HEADER.unpack_from(packet)
    assert magic==b"INT8" and kind==1 and stochastic in (0,1) and bucket>0
    assert blocks==(dim+bucket-1)//bucket and len(packet)==24+4*blocks+dim
    scale=np.frombuffer(packet,dtype="<f4",count=blocks,offset=24)
    q=np.frombuffer(packet,dtype=np.int8,count=dim,offset=24+4*blocks).astype(np.float32)
    return torch.from_numpy(q*np.repeat(scale,bucket)[:dim]).to(device),None

def decode_exchange(packet,device):
    if packet[:4]==b"INT8":return decode_int8(packet,device)
    if packet[:4]!=b"FP16":return decode_packet(packet,device)
    magic,kind,flag,reserved,dim,count=HEADER.unpack_from(packet)
    assert kind==1 and flag==reserved==0 and dim==count and len(packet)==24+2*count
    a=np.frombuffer(packet,dtype="<f2",offset=24).astype(np.float32)
    return torch.from_numpy(a).to(device),None

def encode_masked(vector,mask,known=None):
    changed=known is None or not torch.equal(mask,known)
    bits=np.packbits(mask.cpu().numpy(),bitorder="little").tobytes() if changed else b""
    values=vector[mask].detach().cpu().numpy().astype("<f4",copy=False)
    return HEADER.pack(b"MASK",1,int(changed),0,vector.numel(),len(values))+bits+values.tobytes()

def decode_masked(packet,device,known=None):
    magic,kind,changed,reserved,dim,count=HEADER.unpack_from(packet)
    assert magic==b"MASK" and kind==1 and reserved==0 and changed in (0,1)
    length=(dim+7)//8 if changed else 0
    assert len(packet)==24+length+4*count
    if changed:
        mask=torch.from_numpy(np.unpackbits(np.frombuffer(packet,dtype=np.uint8,count=length,offset=24),bitorder="little")[:dim].astype(bool)).to(device)
    else:
        assert known is not None
        mask=known.clone()
    assert int(mask.sum())==count
    values=torch.from_numpy(np.frombuffer(packet,dtype="<f4",offset=24+length,count=count).copy()).to(device)
    vector=torch.zeros(dim,device=device);vector[mask]=values
    return vector,mask


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", type=canonical_method, choices=METHODS, required=True)
    p.add_argument("--dataset", choices=["mnist", "fmnist", "cifar10", "cifar100", "synthetic_check"],
                   default="cifar10")
    p.add_argument("--model", choices=["mlp", "convnet", "lenet", "vgg", "wide_mlp"], default="vgg")
    for flag, default in [("num_clients",10),("comm_rounds",100),("local_epochs",5),
                          ("batch_size",64),("runs",5),("seed",42),("checkpoint_every",5),
                          ("eval_every",1),("threads",1),("dst_adjust_interval",1),
                          ("dst_adjust_epoch",1),("dgc_warmup_rounds",4),
                          ("prior_local_steps",20),("prior_prox_steps",5)]:
        p.add_argument("--"+flag, type=int, default=default)
    for flag, default in [("alpha",.5),("lr",.01),("proximal_coef",.01),("k0",.1),
                          ("kmin",.01),("participation",1.),("client_test_split",0.),
                          ("sparsity",.5),("dst_prune_fraction",.3),("dst_stop_fraction",.75),
                          ("dgc_momentum",.9),("dgc_clip_norm",1.),
                          ("dgc_warmup_retention",.25),("dgc_warmup_lr_factor",.1),
                          ("prior_lambda",15.),("prior_personal_lr",.01),
                          ("prior_eta",.05),("prior_beta",1.)]:
        p.add_argument("--"+flag, type=float, default=default)
    p.add_argument("--local_steps",type=int,default=0)
    p.add_argument("--tensor_batches",action="store_true")
    p.add_argument("--validation_only",action="store_true",help="Never evaluate the official test set in tuning runs.")
    p.add_argument("--lr_schedule",choices=["constant","cosine"],default="constant")
    p.add_argument("--aggregation", choices=["auto","sample","uniform","gap"], default="auto")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--checkpoint_dir", default="./experiments_v4")
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--no_cuda", action="store_true")
    p.add_argument("--cache_data", action="store_true",
                   help="Cache exact unaugmented MNIST/Fashion-MNIST transforms.")
    p.add_argument("--no_error_feedback", action="store_true",
                   help="Ablate error feedback for proposed/fixed_topk_ef; requires fresh runs.")
    p.add_argument("--wire_precision",choices=["float32","float16","int8"],default="float32")
    p.add_argument("--uplink_int8",action="store_true",help="int8 stochastic uplink; downlink per --wire_precision")
    p.add_argument("--int8_bucket",type=int,default=512)
    p.add_argument("--cached_masks",action="store_true")
    p.add_argument("--temperature",type=float,default=1.0)
    p.add_argument("--calibration",choices=["all","first_active"],default="all")
    p.add_argument("--schedule_horizon",type=int,default=0)
    p.add_argument("--trace",action="store_true")
    return p


def main():
    args = parser().parse_args()
    print(METHOD_DETAILS[args.method], flush=True)
    if args.method == "dgc":
        print("DGC: one minibatch gradient per round; --local_epochs does not apply. "
              "Partial participation is an FL extension of synchronous DGC.", flush=True)
    if args.method == "prior":
        print("PRIOR: --prior_local_steps controls sampled-batch outer steps; --local_epochs does not apply.", flush=True)
        if args.client_test_split == 0:
            print("PRIOR personalized accuracy is unmeasured: use --client_test_split 0.2 for client holdouts.", flush=True)
    results = [run_one(args, args.seed + i) for i in range(args.runs)]
    acc = np.array([r["test_accuracy"] for r in results if r["test_accuracy"] is not None])
    traffic = np.array([r["total_application_bytes"] for r in results])
    summary = {
        "version": VERSION, "runs": results,
        "mean_accuracy": float(acc.mean()) if len(acc) else None,
        "sample_std_accuracy": float(acc.std(ddof=1)) if len(acc) > 1 else None,
        "mean_total_application_mib": float(traffic.mean()/2**20),
        "sample_std_total_application_mib": float(traffic.std(ddof=1)/2**20) if len(acc) > 1 else None,
        "uncertainty_note": "Sample SD across seeds; null when only one seed. Not a confidence interval.",
    }
    # Distinct fresh attempts cannot leave a first-match stale result log.
    path = Path(args.checkpoint_dir) / ("summary_" + digest([r["directory"] for r in results])[:16] + ".json")
    atomic_save(path, summary)
    print(json.dumps({k:v for k,v in summary.items() if k != "runs"}, indent=2))
    print(f"Summary: {path.resolve()}")


_original_get_model = get_model
def get_model(name, classes, channels=1, size=28):
    if name=="wide_mlp":return WideMLP(classes,channels,size)
    return _original_get_model(name,classes,channels,size)

if __name__ == "__main__":
    main()
