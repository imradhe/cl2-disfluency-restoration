"""A restoration classifier on frozen BERT embeddings, with optional duration inputs.

BERT only reads the cleaned transcript; it is not trained. For every gap the classifier sees the
embeddings of the word before it and the word after it, whether a new utterance starts there and,
depending on the variant, the numbers from durations.Timing.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from . import tasks_bert
from .tasks import SLOTS, restoration_metrics, tune

VARIANTS = ('text', 'duration', 'pause')
BIASES = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
BLOCK = 200_000                              # gaps whose vectors are held in memory at one time


def offsets(examples):
    """Where each window's vectors start: [CLS], one per word, the closing [SEP]."""
    return np.concatenate([[0], np.cumsum([len(ex['words']) + 2 for ex in examples])]).astype(np.int64)


def embed(examples, path, log, device='mps', batch_size=64):
    """Write the frozen BERT vectors of every window to a float16 array on disk; reuse it if present."""
    start = offsets(examples)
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
        positions = [0] + positions + [len(ids) - 1]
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


class Gaps:
    """One row per gap in window order, so a block of rows needs only a contiguous run of vectors."""

    def __init__(self, examples, index, timing, variant):
        previous, targets, extra = [], [], []
        for example, first in zip(examples, offsets(examples)):
            n = len(example['words'])
            previous.append(np.arange(first, first + n + 1))        # vector before gap i; the next one follows it
            targets.extend(tasks_bert.slot_targets(example, index))
            inputs = np.zeros((n + 1, 1), dtype=np.float32)
            inputs[:n, 0] = example['starts']
            if variant != 'text':
                inputs = np.hstack([inputs, timing(example, variant)])
            extra.append(inputs)
        self.previous = torch.from_numpy(np.concatenate(previous))
        self.targets = torch.tensor(targets)
        self.extra = torch.from_numpy(np.concatenate(extra).astype(np.float32))
        self.sizes = [len(ex['words']) + 1 for ex in examples]

    def __len__(self):
        return len(self.previous)

    def block(self, vectors, a, b, device):
        low, high = int(self.previous[a]), int(self.previous[b - 1]) + 2
        held = torch.from_numpy(np.array(vectors[low:high])).to(device).float()
        return held, (self.previous[a:b] - low).to(device), self.extra[a:b].to(device), self.targets[a:b].to(device)


class Classifier(nn.Module):
    def __init__(self, dimension, extra, outputs, hidden=512):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.layers = nn.Sequential(nn.Linear(2 * dimension + extra, hidden), nn.GELU(), nn.Dropout(0.2),
                                    nn.Linear(hidden, outputs))

    def forward(self, previous, following, extra):
        return self.layers(torch.cat([self.norm(previous), self.norm(following), extra], dim=1))


@torch.no_grad()
def scores(net, gaps, vectors, size, device):
    """(gaps, SLOTS, classes) scores, split back into windows."""
    net.eval()
    out = []
    for a in range(0, len(gaps), BLOCK):
        held, at, extra, _ = gaps.block(vectors, a, min(a + BLOCK, len(gaps)), device)
        for s in range(0, len(at), 4096):
            p = at[s:s + 4096]
            out.append(net(held[p], held[p + 1], extra[s:s + 4096]).cpu().numpy())
    flat = np.concatenate(out).reshape(-1, SLOTS, size)
    return np.split(flat, np.cumsum(gaps.sizes)[:-1])


def loss_of(window_scores, gaps, size):
    values = torch.from_numpy(np.concatenate(window_scores)).reshape(-1, size)
    return float(nn.functional.cross_entropy(values, gaps.targets.reshape(-1), ignore_index=-100))


def fit(net, gaps, vectors, size, log, device, epochs, batch_size=1024, rate=1e-3, seed=42):
    """Train on the cached vectors and keep the epoch with the lowest development loss."""
    rng = np.random.default_rng(seed)
    loss_function = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    train, history, best = gaps['train'], [], None
    for epoch in range(1, epochs + 1):
        net.train()
        began, running, count = time.time(), 0.0, 0
        edges = sorted({0, len(train), *range(int(rng.integers(1, BLOCK)), len(train), BLOCK)})
        for j in rng.permutation(len(edges) - 1):
            held, at, extra, targets = train.block(vectors['train'], edges[j], edges[j + 1], device)
            order = torch.from_numpy(rng.permutation(len(at))).to(device)
            for s in range(0, len(order), batch_size):
                pick = order[s:s + batch_size]
                p = at[pick]
                logits = net(held[p], held[p + 1], extra[pick])
                loss = loss_function(logits.reshape(-1, size), targets[pick].reshape(-1))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                running += loss.detach()
                count += 1
            if device == 'mps':
                torch.mps.empty_cache()
        schedule.step()
        dev = loss_of(scores(net, gaps['dev'], vectors['dev'], size, device), gaps['dev'], size)
        history.append({'epoch': epoch, 'train_loss': float(running) / count, 'dev_loss': dev,
                        'seconds': time.time() - began})
        log(f'epoch {epoch}/{epochs} train {history[-1]["train_loss"]:.4f} dev {dev:.4f} '
            f'({history[-1]["seconds"]:.0f} s)')
        if best is None or dev < best[0]:
            best = (dev, epoch, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[2])
    return history, best[1]


def run(data, vectors, timing, variant, checkpoint, log, device='mps', epochs=8, seed=42):
    torch.manual_seed(seed)
    vocab = tasks_bert.build_unit_vocab(data['train'])
    index = {u: i for i, u in enumerate(vocab)}
    size = len(vocab)
    gaps = {split: Gaps(data[split], index, timing, variant) for split in data}
    width = gaps['train'].extra.shape[1]
    log(f'{variant}: {len(gaps["train"])} training gaps, {size} classes, {width} extra inputs')
    net = Classifier(vectors['train'].shape[1], width, size * SLOTS).to(device)
    history, chosen_epoch = fit(net, gaps, vectors, size, log, device, epochs, seed=seed)
    found = {split: scores(net, gaps[split], vectors[split], size, device) for split in ('dev', 'test')}

    def decoder(split):
        return lambda bias: tasks_bert.decode_restoration(data[split], found[split], vocab, bias)

    bias, trials = tune(data['dev'], decoder('dev'), BIASES)
    result = {'variant': variant, 'classes': size, 'extra_inputs': width, 'epochs': epochs,
              'chosen_epoch': chosen_epoch, 'history': history, 'tuned_bias': bias, 'dev_trials': trials,
              'dev': restoration_metrics(data['dev'], decoder('dev')(bias)),
              'test': restoration_metrics(data['test'], decoder('test')(bias)),
              'test_untuned': restoration_metrics(data['test'], decoder('test')(0.0))}
    checkpoint.mkdir(parents=True, exist_ok=True)
    torch.save({'state': net.state_dict(), 'vocab': vocab, 'variant': variant,
                'timing': timing.state()}, checkpoint / f'{variant}.pt')
    return result


def export(checkpoint, folder, bias):
    """Turn a saved classifier into safetensors weights plus the labels and timing scales it needs."""
    from safetensors.torch import save_file

    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in saved['state'].items()}, folder / 'model.safetensors')
    info = {'variant': saved['variant'], 'encoder': 'bert-base-uncased', 'slots': SLOTS, 'bias': bias,
            'labels': saved['vocab'], 'timing': saved['timing']}
    (folder / 'classifier.json').write_text(json.dumps(info, ensure_ascii=False))
    return folder


def load(folder, device='cpu'):
    """(classifier, info, timing) from an exported folder. The inputs are built with Gaps and embed."""
    from safetensors.torch import load_file

    from .durations import WIDTH, Timing

    folder = Path(folder)
    info = json.loads((folder / 'classifier.json').read_text())
    state = load_file(folder / 'model.safetensors')
    width = 1 + WIDTH.get(info['variant'], 0)
    net = Classifier(len(state['norm.weight']), width, len(info['labels']) * info['slots'])
    net.load_state_dict(state)
    timing = Timing()
    for key, value in info['timing'].items():
        setattr(timing, key, value)
    return net.to(device).eval(), info, timing
