"""Tagging with a classifier on frozen BERT vectors.

BERT reads the verbatim transcript and is not trained. Each word is represented by the vector at its
first word piece, and a small classifier maps that vector to one of the ten tagging classes. The
fine-tuned tagger in tasks_bert.py uses the same inputs and the same first-piece rule, but a linear
layer on top and an updated encoder.
"""
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from . import tasks_bert
from .tasks import CLASSES, tagging_metrics

BLOCK = 200_000                              # words whose vectors are held in memory at one time


def word_offsets(examples):
    """Where each window's word vectors start in the stored array."""
    return np.concatenate([[0], np.cumsum([len(ex['words']) for ex in examples])]).astype(np.int64)


def embed(examples, path, log, device='mps', batch_size=64):
    """Write the frozen BERT vector of every word to a float16 array on disk; reuse it if present."""
    start = word_offsets(examples)
    if path.exists():
        saved = np.load(path, mmap_mode='r')
        if saved.shape[0] == start[-1]:
            return saved
    model = tasks_bert.snapshot()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    encode = tasks_bert.Encoder(tokenizer)
    items = []
    for example in examples:
        ids, positions = encode(example)
        items.append({'ids': ids, 'positions': positions, 'targets': [0] * len(positions)})
    net = AutoModel.from_pretrained(model, local_files_only=True, add_pooling_layer=False).to(device).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.partial.npy')
    out = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float16,
                                    shape=(int(start[-1]), net.config.hidden_size))
    began = time.time()
    chosen_batches = tasks_bert.batches(items, batch_size)
    with torch.no_grad():
        for number, chosen in enumerate(chosen_batches, 1):
            ids, mask, rows, columns, _ = tasks_bert.collate(items, chosen, tokenizer.pad_token_id, device)
            hidden = net(input_ids=ids, attention_mask=mask).last_hidden_state[rows, columns]
            values = hidden.float().cpu().numpy().astype(np.float16)
            used = 0
            for i in chosen:
                n = len(items[i]['positions'])
                out[start[i]:start[i] + n] = values[used:used + n]
                used += n
            if device == 'mps' and number % 100 == 0:
                torch.mps.empty_cache()
            if number % 100 == 0 or number == len(chosen_batches):
                log(f'{path.stem}: embedded batch {number}/{len(chosen_batches)} in {time.time() - began:.0f} s')
    out.flush()
    del out
    partial.rename(path)
    return np.load(path, mmap_mode='r')


class Tagger(nn.Module):
    def __init__(self, dimension, outputs=len(CLASSES), hidden=512):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.layers = nn.Sequential(nn.Linear(dimension, hidden), nn.GELU(), nn.Dropout(0.2),
                                    nn.Linear(hidden, outputs))

    def forward(self, x):
        return self.layers(self.norm(x))


def targets_of(examples, index):
    return np.concatenate([[index[t] for t in ex['tags']] for ex in examples]).astype(np.int64)


def split_windows(flat, examples):
    """Cut a flat per-word array back into one piece per window."""
    return np.split(flat, word_offsets(examples)[1:-1])


@torch.no_grad()
def logits(net, vectors, device):
    net.eval()
    out = []
    for a in range(0, len(vectors), BLOCK):
        held = torch.from_numpy(np.array(vectors[a:a + BLOCK])).to(device).float()
        out.append(net(held).cpu().numpy())
    return np.concatenate(out)


def fit(net, vectors, targets, dev_vectors, dev_targets, log, device, epochs, batch_size=1024, rate=1e-3, seed=42):
    """Train on the cached vectors and keep the epoch with the lowest development loss."""
    rng = np.random.default_rng(seed)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    total = len(vectors)
    edges = list(range(0, total, BLOCK)) + [total]
    history, best = [], None
    for epoch in range(1, epochs + 1):
        net.train()
        began, running, count = time.time(), 0.0, 0
        for j in rng.permutation(len(edges) - 1):
            a, b = edges[j], edges[j + 1]
            held = torch.from_numpy(np.array(vectors[a:b])).to(device).float()
            labels = torch.from_numpy(targets[a:b]).to(device)
            order = torch.from_numpy(rng.permutation(b - a)).to(device)
            for s in range(0, len(order), batch_size):
                pick = order[s:s + batch_size]
                loss = loss_function(net(held[pick]), labels[pick])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                running += loss.detach()
                count += 1
            if device == 'mps':
                torch.mps.empty_cache()
        schedule.step()
        dev = float(nn.functional.cross_entropy(torch.from_numpy(logits(net, dev_vectors, device)),
                                                torch.from_numpy(dev_targets)))
        history.append({'epoch': epoch, 'train_loss': float(running) / count, 'dev_loss': dev,
                        'seconds': time.time() - began})
        log(f'epoch {epoch}/{epochs} train {history[-1]["train_loss"]:.4f} dev {dev:.4f} '
            f'({history[-1]["seconds"]:.0f} s)')
        if best is None or dev < best[0]:
            best = (dev, epoch, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[2])
    return history, best[1]


def run(data, vectors, log, device='mps', epochs=8, seed=42):
    torch.manual_seed(seed)
    index = {c: i for i, c in enumerate(CLASSES)}
    targets = {split: targets_of(data[split], index) for split in data}
    net = Tagger(vectors['train'].shape[1]).to(device)
    log(f'{len(targets["train"])} training words, {len(CLASSES)} classes')
    history, chosen = fit(net, vectors['train'], targets['train'], vectors['dev'], targets['dev'],
                          log, device, epochs, seed=seed)
    result = {'chosen_epoch': chosen, 'epochs': epochs, 'history': history}
    for split in ('dev', 'test'):
        flat = logits(net, vectors[split], device).argmax(axis=1)
        predicted = [[CLASSES[k] for k in window] for window in split_windows(flat, data[split])]
        result[split] = tagging_metrics([ex['tags'] for ex in data[split]], predicted)
    return result
