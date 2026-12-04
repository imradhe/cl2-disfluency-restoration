"""BERT models for the two tasks: a word tagger and a gap restorer."""
import json
import math
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .tasks import (CLASSES, NONE, SLOTS, decode_unit, interleave, restoration_metrics, tagging_metrics,
                    tune)


class Encoder:
    """[CLS] words [SEP] words ... [SEP]; [SEP] also separates utterances."""

    def __init__(self, tokenizer, max_length=256):
        self.tokenizer, self.max_length = tokenizer, max_length
        self.cache = {}

    def pieces(self, word):
        if word not in self.cache:
            self.cache[word] = self.tokenizer.encode(word, add_special_tokens=False) or [self.tokenizer.unk_token_id]
        return self.cache[word]

    def __call__(self, example):
        ids, positions = [self.tokenizer.cls_token_id], []
        for i, word in enumerate(example['words']):
            if example['starts'][i] and i:
                ids.append(self.tokenizer.sep_token_id)
            positions.append(len(ids))
            ids.extend(self.pieces(word))
        ids.append(self.tokenizer.sep_token_id)
        if len(ids) > self.max_length:
            raise ValueError('Window longer than max_length; lower --max-words')
        return ids, positions


class Net(nn.Module):
    def __init__(self, path, outputs, pretrained=True):
        super().__init__()
        if pretrained:
            self.encoder = AutoModel.from_pretrained(path, local_files_only=True, add_pooling_layer=False)
        else:                                   # architecture only; trained weights are loaded afterwards
            config = AutoConfig.from_pretrained(path, local_files_only=True)
            self.encoder = AutoModel.from_config(config, add_pooling_layer=False)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, outputs)

    def forward(self, ids, mask, rows, columns):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.head(self.dropout(hidden[rows, columns]))


def snapshot(cache='.cache/hf/hub', name='bert-base-uncased'):
    folder = Path(cache) / f"models--{name.replace('/', '--')}" / 'snapshots'
    return str(sorted(folder.iterdir())[-1])


def batches(items, batch_size, rng=None):
    """Batches of similar length; shuffled for training."""
    order = list(range(len(items)))
    if rng:
        rng.shuffle(order)
        chunk = batch_size * 50
        order = [i for a in range(0, len(order), chunk)
                 for i in sorted(order[a:a + chunk], key=lambda i: len(items[i]['ids']))]
    else:
        order.sort(key=lambda i: len(items[i]['ids']))
    out = [order[a:a + batch_size] for a in range(0, len(order), batch_size)]
    if rng:
        rng.shuffle(out)
    return out


def collate(items, chosen, pad, device):
    longest = max(len(items[i]['ids']) for i in chosen)
    longest = (longest + 15) // 16 * 16                   # fewer distinct shapes for the GPU
    ids = torch.full((len(chosen), longest), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    rows, columns, targets = [], [], []
    for r, i in enumerate(chosen):
        item = items[i]
        ids[r, :len(item['ids'])] = torch.tensor(item['ids'])
        mask[r, :len(item['ids'])] = 1
        rows.extend([r] * len(item['positions']))
        columns.extend(item['positions'])
        targets.extend(item['targets'])
    # Long runs build one GPU graph per tensor shape, so round the number of picked positions up too.
    extra = -len(rows) % 256
    empty = [-100] * len(targets[0]) if isinstance(targets[0], list) else -100
    rows.extend([0] * extra)
    columns.extend([0] * extra)
    targets.extend([empty] * extra)
    return (ids.to(device), mask.to(device), torch.tensor(rows, device=device),
            torch.tensor(columns, device=device), torch.tensor(targets, device=device))


def train(net, items, loss_function, pad, device, epochs, batch_size, learning_rate, seed, on_epoch, log):
    rng = random.Random(seed)
    steps = epochs * math.ceil(len(items) / batch_size)
    optimizer = torch.optim.AdamW([
        {'params': net.encoder.parameters(), 'lr': learning_rate},
        {'params': net.head.parameters(), 'lr': learning_rate * 20}], weight_decay=0.01)
    warmup = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup))))
    step, history, started = 0, [], time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        running, count = 0.0, 0
        for chosen in batches(items, batch_size, rng):
            ids, mask, rows, columns, targets = collate(items, chosen, pad, device)
            loss = loss_function(net(ids, mask, rows, columns), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            running += loss.detach()
            count += 1
            if device == 'mps' and step % 200 == 0:
                torch.mps.empty_cache()
            if step % 100 == 0 or step == 10:
                log(f'epoch {epoch} step {step}/{steps} loss {float(running) / count:.4f} '
                    f'steps_per_s {step / (time.time() - started):.2f}')
        summary = {'epoch': epoch, 'loss': float(running) / max(1, count), 'seconds': time.time() - started}
        summary.update(on_epoch(epoch))
        history.append(summary)
        log(f'epoch {epoch} done {summary}')
    return history


@torch.no_grad()
def logits_for(net, items, pad, device, batch_size):
    net.eval()
    out = [None] * len(items)
    for chosen in batches(items, batch_size):
        ids, mask, rows, columns, _ = collate(items, chosen, pad, device)
        values = net(ids, mask, rows, columns).float().cpu().numpy()
        offset = 0
        for i in chosen:
            n = len(items[i]['positions'])
            out[i] = values[offset:offset + n]
            offset += n
    return out


def run_tagger(data, out, log, device='mps', epochs=2, batch_size=32, learning_rate=3e-5, seed=42, save=True):
    torch.manual_seed(seed)
    path = snapshot()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    encode = Encoder(tokenizer)
    index = {c: i for i, c in enumerate(CLASSES)}

    def items(examples):
        result = []
        for ex in examples:
            ids, positions = encode(ex)
            result.append({'ids': ids, 'positions': positions, 'targets': [index[t] for t in ex['tags']]})
        return result

    prepared = {split: items(examples) for split, examples in data.items()}
    net = Net(path, len(CLASSES)).to(device)
    pad = tokenizer.pad_token_id

    def evaluate(split):
        logits = logits_for(net, prepared[split], pad, device, batch_size * 2)
        predicted = [[CLASSES[k] for k in x.argmax(axis=1)] for x in logits]
        return tagging_metrics([ex['tags'] for ex in data[split]], predicted)

    def on_epoch(epoch):
        m = evaluate('dev')
        return {'dev_macro_f1': m['macro_f1'], 'dev_binary_f1': m['binary']['f1']}

    history = train(net, prepared['train'], nn.CrossEntropyLoss(), pad, device, epochs, batch_size,
                    learning_rate, seed, on_epoch, log)
    result = {'dev': evaluate('dev'), 'test': evaluate('test'), 'history': history}
    if save:
        out.mkdir(parents=True, exist_ok=True)
        torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'classes': CLASSES}, out / 'model.pt')
    return result


def build_unit_vocab(examples, minimum=20):
    counts = Counter(u for ex in examples for gap in ex['units'] for u in gap)
    labels = {u.split('|')[0] for u in counts}
    return [NONE] + sorted(u for u, c in counts.items() if c >= minimum) + sorted(f'{l}|<unk>' for l in labels)


def slot_targets(example, index):
    """Class numbers for the SLOTS units of every gap; -100 marks the gap that belongs to the next window."""
    targets = []
    for i, units in enumerate(example['units']):
        if i == len(example['words']) and not example['score_end']:
            targets.append([-100] * SLOTS)
            continue
        row = [index[u] if u in index else index.get(u.split('|')[0] + '|<unk>', 0) for u in units[:SLOTS]]
        targets.append(row + [0] * (SLOTS - len(row)))
    return targets


def decode_restoration(examples, scores, vocab, bias):
    """Turn (gaps, SLOTS, classes) scores per window into removed words; a positive bias inserts more."""
    predictions = []
    for example, window in zip(examples, scores):
        adjusted = window.copy()
        adjusted[:, :, 0] -= bias
        gaps = []
        for i, row in enumerate(adjusted.argmax(axis=2)):
            gap = []
            for k in row:
                if k == 0:
                    break
                if vocab[k].endswith('|<unk>'):            # a type with no usable word: insert nothing
                    continue
                value = decode_unit(vocab[k], example['words'][i:i + 3])
                if value:
                    gap.append(value)
            gaps.append(gap)
        predictions.append(gaps)
    return predictions


def run_restorer(data, out, log, device='mps', epochs=3, batch_size=32, learning_rate=3e-5, seed=42, save=True):
    torch.manual_seed(seed)
    path = snapshot()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    encode = Encoder(tokenizer)
    vocab = build_unit_vocab(data['train'])
    index = {u: i for i, u in enumerate(vocab)}
    size = len(vocab)
    log(f'restoration classes: {size}')

    def items(examples):
        result = []
        for ex in examples:
            ids, positions = encode(ex)
            positions = positions + [len(ids) - 1]        # the final [SEP] stands for the trailing gap
            result.append({'ids': ids, 'positions': positions, 'targets': slot_targets(ex, index)})
        return result

    prepared = {split: items(examples) for split, examples in data.items()}
    net = Net(path, size * SLOTS).to(device)
    pad = tokenizer.pad_token_id
    cross_entropy = nn.CrossEntropyLoss(ignore_index=-100)

    def loss_function(logits, targets):
        return cross_entropy(logits.view(-1, size), targets.view(-1))

    def decoder(split):
        logits = logits_for(net, prepared[split], pad, device, batch_size * 2)
        reshaped = [x.reshape(-1, SLOTS, size) for x in logits]
        return lambda bias: decode_restoration(data[split], reshaped, vocab, bias)

    def on_epoch(epoch):
        m = restoration_metrics(data['dev'], decoder('dev')(0.0))
        return {'dev_gap_f1': m['gap_detection']['f1'], 'dev_typed_f1': m['restored_typed']['f1'],
                'dev_wer_cleaned': m['wer_cleaned'], 'dev_wer_restored': m['wer_restored']}

    history = train(net, prepared['train'], loss_function, pad, device, epochs, batch_size, learning_rate,
                    seed, on_epoch, log)
    dev, test = decoder('dev'), decoder('test')
    bias, trials = tune(data['dev'], dev, [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    result = {'classes': size, 'history': history, 'tuned_bias': bias, 'dev_trials': trials,
              'dev': restoration_metrics(data['dev'], dev(bias)),
              'test': restoration_metrics(data['test'], test(bias)),
              'test_untuned': restoration_metrics(data['test'], test(0.0))}
    if save:
        out.mkdir(parents=True, exist_ok=True)
        torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'vocab': vocab}, out / 'model.pt')
    return result


# ---------------------------------------------------------------- export and reuse

def export(checkpoint, folder, bias=0.0, cache='.cache/hf/hub'):
    """Turn a training checkpoint into a self-contained folder (safetensors, labels, tokenizer)."""
    from safetensors.torch import save_file

    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in saved['state'].items()}, folder / 'model.safetensors')
    kind = 'tagger' if 'classes' in saved else 'restorer'
    info = {'kind': kind, 'labels': saved['classes' if kind == 'tagger' else 'vocab'], 'slots': SLOTS, 'bias': bias}
    (folder / 'labels.json').write_text(json.dumps(info, ensure_ascii=False))
    for name in ('config.json', 'vocab.txt', 'tokenizer.json', 'tokenizer_config.json'):
        shutil.copy(Path(snapshot(cache)) / name, folder / name)
    return folder


def load(folder, device='cpu', bias=None):
    """Return a function over a list of words: tags for a tagger, restored words for a restorer.

    For a restorer, a higher bias inserts more; 0 is conservative. Default: the value saved at export.
    """
    from safetensors.torch import load_file

    folder = Path(folder)
    info = json.loads((folder / 'labels.json').read_text())
    labels = info['labels']
    insert_bias = info['bias'] if bias is None else bias
    outputs = len(labels) * (info['slots'] if info['kind'] == 'restorer' else 1)
    net = Net(str(folder), outputs, pretrained=False)
    net.load_state_dict(load_file(folder / 'model.safetensors'))
    net.to(device).eval()
    encode = Encoder(AutoTokenizer.from_pretrained(str(folder), local_files_only=True))

    @torch.no_grad()
    def run(words, starts=None):
        words = [w.lower() for w in words]
        example = {'words': words, 'starts': starts or [i == 0 for i in range(len(words))]}
        ids, positions = encode(example)
        if info['kind'] == 'restorer':
            positions = positions + [len(ids) - 1]
        batch = torch.tensor([ids], device=device)
        scores = net(batch, torch.ones_like(batch), torch.zeros(len(positions), dtype=torch.long, device=device),
                     torch.tensor(positions, device=device)).float().cpu().numpy()
        if info['kind'] == 'tagger':
            return [labels[k] for k in scores.argmax(axis=1)]
        scores = scores.reshape(-1, info['slots'], len(labels))
        scores[:, :, 0] -= insert_bias
        gaps = []
        for i, row in enumerate(scores.argmax(axis=2)):
            gap = []
            for k in row:
                if k == 0:
                    break
                if not labels[k].endswith('|<unk>'):
                    value = decode_unit(labels[k], words[i:i + 3])
                    if value:
                        gap.append(value)
            gaps.append(gap)
        return interleave(words, gaps)

    return run
