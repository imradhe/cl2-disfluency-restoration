"""Fold-fitted lexical surprisal and target-hidden DLT classification.

The default reparses the entire fluent utterance with each candidate deleted.
An optional local-window control parses four context words. Neither condition
uses a parse containing the candidate. PCFG syntactic surprisal is deliberately
absent. Timing is a separately identified control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial.hermite import hermgauss
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from .classification import (balanced_test_indices, context_matrix,
                             metrics, prepare, task_labels, timing_matrix)
from .data import read_jsonl
from .embedding_classification import aggregate, conversation_folds
from .features import dlt

VERSION = 1
FEATURE_NAMES = ['left_lexical_surprisal', 'right_lexical_surprisal',
                 'left_integration_cost', 'right_integration_cost',
                 'left_storage_cost', 'right_storage_cost',
                 'left_context_available', 'right_context_available']


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def utterance_lm_rows(tokens, vocabulary):
    """Queries exclude the candidate, even when its label is fluent.

    Source labels define fluent context, as in the existing benchmark. The LM
    is later fitted exclusively on fluent sentences from training conversations.
    """
    ids = np.array([vocabulary[(t['spoken'] or t['raw']).lower()] for t in tokens], dtype=np.int32)
    fluent = np.flatnonzero([t['label']=='O' for t in tokens])
    words = ids[fluent]
    padded = np.r_[0, 0, words, 1].astype(np.int32)
    trigrams = np.lib.stride_tricks.sliding_window_view(padded, 3).copy()
    queries = np.zeros((len(tokens), 2, 3), dtype=np.int32)
    contexts = np.tile([0, 0, 1, 1], (len(tokens), 1)).astype(np.int32)
    for i in range(len(tokens)):
        before = int(np.searchsorted(fluent, i, side='left'))
        after = int(np.searchsorted(fluent, i, side='right'))
        if before:
            queries[i, 0] = padded[before-1:before+2]
            contexts[i, 1] = words[before-1]
        if before > 1:
            contexts[i, 0] = words[before-2]
        if after < len(words):
            queries[i, 1] = [padded[before], padded[before+1], words[after]]
            contexts[i, 2] = words[after]
        if after+1 < len(words):
            contexts[i, 3] = words[after+1]
    return queries, trigrams, contexts


def prepare_lm(processed, directory, arrays, manifest, vocabulary):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    signature = {'version': VERSION, 'source_sha256': manifest['source_sha256'],
                 'examples': manifest['examples'], 'candidate_word_hidden': True}
    marker = directory/'lm_manifest.json'
    if marker.exists():
        if json.loads(marker.read_text()) != signature:
            raise ValueError('Psycholinguistic cache differs from source/version')
    else:
        lookup = {word:i for i,word in enumerate(vocabulary)}
        queries, grams, groups = [], [], []
        offset = 0
        for side_index, side in enumerate(read_jsonl(processed)):
            side_q, side_g = [], []
            for _, utterance in groupby(side['tokens'], key=lambda t:t['utt']):
                tokens = [t for t in utterance if t['kind']!='NOISE' and t['label']!='NOISE']
                if not tokens:
                    continue
                q,g,c = utterance_lm_rows(tokens, lookup)
                if not np.array_equal(c, arrays['contexts'][offset:offset+len(tokens)]):
                    raise ValueError('Candidate alignment differs from existing full-corpus cache')
                offset += len(tokens)
                side_q.append(q)
                side_g.append(g)
            if side_q:
                queries.append(np.concatenate(side_q))
                all_grams = np.concatenate(side_g)
                grams.append(all_grams)
                groups.append(np.full(len(all_grams), int(side['conv']), dtype=np.int32))
            if (side_index+1)%500==0:
                print(f'LM preparation: {side_index+1:,} sides, {offset:,} candidates', flush=True)
        assert offset==manifest['examples']
        for name,parts in [('queries',queries), ('lm_trigrams',grams), ('lm_groups',groups)]:
            np.save(directory/(name+'.npy'), np.concatenate(parts))
        save_json(marker, signature)
    return {name:np.load(directory/(name+'.npy'), mmap_mode='r')
            for name in ['queries','lm_trigrams','lm_groups']}


def encode_ngrams(ngrams, base):
    x = np.asarray(ngrams, dtype=np.int64)
    return (x[...,0]*base+x[...,1])*base+x[...,2]


def lookup_counts(keys, unique, counts):
    indices = np.searchsorted(unique, keys)
    valid = indices < len(unique)
    safe = np.minimum(indices, len(unique)-1)
    return np.where(valid & (unique[safe]==keys), counts[safe], 0)


class TrigramSurprisal:
    """Add-alpha lexical LM; its vocabulary and all counts are training-only."""
    def __init__(self, vocabulary_size, alpha=.1):
        self.base = vocabulary_size+1  # Global identifiers are a schema, not fitted frequencies.
        self.unknown = vocabulary_size
        self.alpha = alpha

    def fit(self, trigrams):
        self.known = np.bincount(trigrams[:,2], minlength=self.base)>0
        self.known[0:2] = True
        self.known[self.unknown] = True
        self.fitted_vocabulary_size = int(self.known[1:].sum())  # EOS + UNK + seen words.
        keys = encode_ngrams(trigrams, self.base)
        self.keys, self.counts = np.unique(keys, return_counts=True)
        self.contexts, self.context_counts = np.unique(keys//self.base, return_counts=True)
        return self

    def transform(self, queries):
        q = np.asarray(queries)
        mapped = np.where(self.known[q], q, self.unknown)
        keys = encode_ngrams(mapped, self.base)
        numerator = lookup_counts(keys, self.keys, self.counts)+self.alpha
        denominator = lookup_counts(keys//self.base, self.contexts, self.context_counts)+self.alpha*self.fitted_vocabulary_size
        return (-np.log(numerator/denominator)).astype(np.float32)


def local_dlt(contexts, vocabulary, directory, parser_model, batch_size=2048):
    """Parse unique four-word observed contexts; never parse candidate words."""
    import spacy
    from spacy.tokens import Doc
    directory = Path(directory)
    nlp = spacy.load(parser_model, disable=['ner','lemmatizer'])
    signature = {'version':VERSION, 'parser':parser_model, 'spacy':spacy.__version__,
                 'parser_version':nlp.meta['version'], 'rows':len(contexts),
                 'contexts_sha256':hashlib.sha256(np.ascontiguousarray(contexts).view(np.uint8)).hexdigest(),
                 'scope':'target-hidden four fluent words; BOS/EOS removed before parsing'}
    marker = directory/'locality_manifest.json'
    output = directory/'locality.npy'
    if marker.exists():
        if json.loads(marker.read_text()) != signature:
            raise ValueError('Locality cache differs from context/parser signature')
        return np.load(output, mmap_mode='r'), signature
    unique, inverse = np.unique(contexts, axis=0, return_inverse=True)
    partial = directory/'unique_locality.npy'
    progress = directory/'locality_progress.json'
    start = 0
    if progress.exists():
        saved = json.loads(progress.read_text())
        if saved['signature'] != signature or saved['unique_contexts']!=len(unique):
            raise ValueError('Partial parse cache signature differs')
        start = saved['completed']
        values = np.lib.format.open_memmap(partial, mode='r+')
    else:
        values = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=(len(unique),4))
    began = time.monotonic()
    for left in range(start, len(unique), batch_size):
        block = unique[left:left+batch_size]
        positions = [np.flatnonzero(row>1) for row in block]
        docs = (Doc(nlp.vocab, words=[vocabulary[int(row[p])] for p in pos])
                for row,pos in zip(block,positions))
        for j,(doc,pos) in enumerate(zip(nlp.pipe(docs,batch_size=512), positions)):
            values[left+j] = 0
            if not len(doc):
                continue
            heads = [-1 if t.head.i==t.i else t.head.i for t in doc]
            ic,sc = dlt(heads)
            for side,position in enumerate([1,2]):
                present = np.flatnonzero(pos==position)
                if len(present):
                    k = int(present[0])
                    values[left+j, side] = ic[k]
                    values[left+j, 2+side] = sc[k]
        values.flush()
        end = min(left+batch_size,len(unique))
        save_json(progress, {'signature':signature,'unique_contexts':len(unique),'completed':end})
        if left==start or end//100000 != left//100000 or end==len(unique):
            print(f'Locality parsing: {end:,}/{len(unique):,} contexts ({time.monotonic()-began:.0f}s this session)', flush=True)
    np.save(output, values[inverse])
    save_json(marker, signature)
    return np.load(output, mmap_mode='r'), signature


def full_sentence_documents(processed, nlp, vocabulary, contexts, skip=0):
    """One target-deleted fluent utterance per fluent candidate, shared otherwise."""
    from spacy.tokens import Doc
    lookup = {word:i for i,word in enumerate(vocabulary)}
    offset = 0
    for side in read_jsonl(processed):
        for _, utterance in groupby(side['tokens'],key=lambda t:t['utt']):
            tokens = [t for t in utterance if t['kind']!='NOISE' and t['label']!='NOISE']
            end = offset+len(tokens)
            if not tokens or end<=skip:
                offset=end
                continue
            fluent = [i for i,t in enumerate(tokens) if t['label']=='O']
            words = [(tokens[i]['spoken'] or tokens[i]['raw']).lower() for i in fluent]
            jobs,others = [],[]
            for i,t in enumerate(tokens):
                left = int(np.searchsorted(fluent,i,side='left'))
                if t['label']=='O':
                    observed = words[:left]+words[left+1:]
                    jobs.append((observed,[(offset+i,left-1,left)]))
                else:
                    others.append((offset+i,left-1,left))
            if others:
                jobs.append((words,others))
            for j,(observed,targets) in enumerate(jobs):
                for row,left,right in targets:
                    for position,column in [(left,1),(right,2)]:
                        expected = int(contexts[row,column])
                        actual = lookup[observed[position]] if 0<=position<len(observed) else column-1
                        if actual!=expected:
                            raise ValueError('Full-sentence parse candidates differ from original contexts')
                yield Doc(nlp.vocab,words=observed), (targets,end if j==len(jobs)-1 else 0)
            offset=end


def full_sentence_dlt(processed, contexts, vocabulary, directory, manifest, parser_model, processes=4):
    """Full-utterance DLT with target deletion, resumable at utterance boundaries."""
    import spacy
    directory=Path(directory)
    nlp=spacy.load(parser_model,disable=['ner','lemmatizer'])
    signature={'version':VERSION,'source_sha256':manifest['source_sha256'],
               'parser':parser_model,'parser_version':nlp.meta['version'],'spacy':spacy.__version__,
               'scope':'entire fluent utterance with candidate deleted before parsing',
               'rows':len(contexts),'candidate_word_hidden':True}
    marker,output=directory/'full_locality_manifest.json',directory/'full_locality.npy'
    if marker.exists():
        if json.loads(marker.read_text())!=signature:
            raise ValueError('Full-sentence locality cache differs from source/parser')
        return np.load(output,mmap_mode='r'),signature
    progress=directory/'full_locality_progress.json'
    skip=0
    if progress.exists():
        saved=json.loads(progress.read_text())
        if saved['signature']!=signature:
            raise ValueError('Partial full-sentence locality cache differs')
        skip=saved['completed_rows']
        values=np.lib.format.open_memmap(output,mode='r+')
    else:
        values=np.lib.format.open_memmap(output,mode='w+',dtype=np.float32,shape=(len(contexts),4))
    began=time.monotonic();completed=skip;documents=0
    stream=full_sentence_documents(processed,nlp,vocabulary,contexts,skip)
    for doc,(targets,utterance_end) in nlp.pipe(stream,as_tuples=True,batch_size=1024,n_process=processes):
        heads=[-1 if t.head.i==t.i else t.head.i for t in doc]
        ic,sc=dlt(heads)
        for row,left,right in targets:
            values[row]=0
            for side,position in enumerate([left,right]):
                if 0<=position<len(doc):
                    values[row,side]=ic[position]
                    values[row,side+2]=sc[position]
        documents+=1
        if utterance_end:
            completed=utterance_end
        if documents%4096==0:
            values.flush()
            save_json(progress,{'signature':signature,'completed_rows':completed})
        if documents%100000==0:
            print(f'Full-sentence locality: {completed:,}/{len(contexts):,} candidates, {documents:,} parses ({time.monotonic()-began:.0f}s this session)',flush=True)
    assert completed==len(contexts)
    values.flush()
    save_json(marker,signature)
    print(f'Full-sentence locality completed: {completed:,} candidates',flush=True)
    return np.load(output,mmap_mode='r'),signature


class NumericWordGLMM(nn.Module):
    """Same variational estimator as the GloVe GLMM, with numeric fixed effects."""
    def __init__(self, features, classes, groups, quadrature=12):
        super().__init__()
        self.head = nn.Linear(features, classes)
        self.random_mean = nn.Parameter(torch.zeros(groups, classes))
        self.random_log_std = nn.Parameter(torch.full((groups,classes), np.log(.5)))
        self.prior_log_std = nn.Parameter(torch.full((classes,), np.log(.5)))
        nodes,weights = hermgauss(quadrature)
        self.register_buffer('nodes', torch.tensor(np.sqrt(2)*nodes,dtype=torch.float32))
        self.register_buffer('node_weights', torch.tensor(weights/np.sqrt(np.pi),dtype=torch.float32))

    def quadrature_logits(self, x, groups):
        mean = self.random_mean[groups]
        log_sd = self.random_log_std[groups].clamp(-8,3)
        mean = torch.where((groups==0)[:,None], torch.zeros_like(mean), mean)
        log_sd = torch.where((groups==0)[:,None], self.prior_log_std.clamp(-5,2), log_sd)
        return self.head(x)[...,None]+mean[...,None]+log_sd.exp()[...,None]*self.nodes

    def losses(self, x, groups, y):
        logits = self.quadrature_logits(x,groups)
        targets = F.one_hot(y,num_classes=self.head.out_features).to(logits.dtype)
        losses = F.binary_cross_entropy_with_logits(logits,targets[...,None].expand_as(logits),reduction='none')
        return (losses*self.node_weights).sum(-1).mean(-1)

    def regularization(self, rows):
        mean, log_sd = self.random_mean[1:], self.random_log_std[1:].clamp(-8,3)
        prior = self.prior_log_std.clamp(-5,2)
        kl = (prior-log_sd+.5*((2*log_sd).exp()+mean.square())/(2*prior).exp()-.5).sum()
        return (kl+.5*(2*prior).exp().sum())/(rows*self.head.out_features)

    def forward(self, x, groups):
        return (self.quadrature_logits(x,groups).sigmoid()*self.node_weights).sum(-1)


def fit_glmm(x, y, context_words, train, test, classes, *, seed, epochs, batch_size, lr, min_count):
    torch.manual_seed(seed)
    counts = np.bincount(context_words[train], minlength=int(context_words.max())+1)
    mapping = np.zeros(len(counts), dtype=np.int64)
    mapping[(counts>0)&(counts<min_count)] = 1
    common = np.flatnonzero(counts>=min_count)
    mapping[common] = np.arange(2,len(common)+2)
    groups = mapping[context_words]
    model = NumericWordGLMM(x.shape[1],classes,int(mapping.max())+1)
    optimizer = torch.optim.AdamW([{'params':model.head.parameters(),'weight_decay':.01},
                                  {'params':[model.random_mean,model.random_log_std,model.prior_log_std], 'weight_decay':0.}],lr=lr)
    counts = np.bincount(y[train], minlength=classes)
    class_weights = torch.tensor(len(train)/(classes*np.maximum(counts,1)),dtype=torch.float32)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(epochs):
        order = rng.permutation(train)
        loss_sum = 0.
        for offset in range(0,len(order),batch_size):
            selected = order[offset:offset+batch_size]
            bx = torch.from_numpy(x[selected])
            bg = torch.from_numpy(groups[selected])
            by = torch.tensor(y[selected],dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = (model.losses(bx,bg,by)*class_weights[by]).mean()+model.regularization(len(train))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())*len(selected)
        history.append({'epoch':epoch+1,'examples_seen':len(train),'weighted_loss':loss_sum/len(train)})
    predicted = []
    with torch.no_grad():
        for offset in range(0,len(test),batch_size):
            selected = test[offset:offset+batch_size]
            predicted.append(model(torch.from_numpy(x[selected]),torch.from_numpy(groups[selected])).argmax(-1).numpy())
    diagnostics = {'estimator':'factorized Gaussian variational OvR logistic GLMM',
                   'quadrature_points':12, 'random_effect':'preceding fluent word',
                   'random_groups':int(mapping.max()), 'minimum_group_count':min_count,
                   'population_std':model.prior_log_std.detach().clamp(-5,2).exp().tolist(),
                   'heldout_unseen_group_rows':int((groups[test]==0).sum()),
                   'fixed_effect_coefficients':model.head.weight.detach().tolist(),
                   'intercepts':model.head.bias.detach().tolist(), 'history':history}
    return np.concatenate(predicted), diagnostics


def feature_columns(view):
    if view=='intercept':
        return []
    if view=='surprisal':
        return [0,1,6,7]
    return list(range(8))


def run(args):
    threadpool_limits(limits=args.threads)
    torch.set_num_threads(args.threads)
    out, cache = Path(args.out), Path(args.feature_cache)
    out.mkdir(parents=True,exist_ok=True)
    arrays,manifest = prepare(args.processed,args.cache)
    vocabulary = json.loads((Path(args.cache)/'vocabulary.json').read_text())
    folds, group_map = conversation_folds(arrays['groups'],arrays['labels'],args.folds,args.fold_manifest)
    settings = {'version':VERSION,'source_sha256':manifest['source_sha256'],
                'groups':group_map,'folds':args.folds,'seed':args.seed,'epochs':args.epochs,
                'alpha':args.alpha,'balancing':'balanced','tasks':args.tasks,
                'views':[f'{model}_{view}' for model in args.models for view in args.views if view!='intercept' or model=='glmm'],
                'parser_model':args.parser_model,'smoothing':.1,'glmm_lr':args.glmm_lr,
                'glmm_batch_size':args.batch_size,'random_min_count':args.random_min_count,
                'candidate_word_hidden':True,'audio_used':False,'phones_used':False,
                'duration_control':'existing transcript timestamps only; separate psych_timing view',
                'locality_scope':args.locality_scope,
                'syntactic_surprisal':'unavailable; no PCFG probabilities or substitutes',
                'sample_limit':None}
    if (out/'settings.json').exists() and json.loads((out/'settings.json').read_text())!=settings:
        raise ValueError('Output settings differ; choose a new output directory')
    save_json(out/'settings.json',settings)
    save_json(out/'data_manifest.json',manifest)
    lm_data = prepare_lm(args.processed,cache,arrays,manifest,vocabulary)
    stage=getattr(args,'stage','all')
    if stage=='lexical':
        # These conditions never select locality columns, so they can train
        # while another process prepares full-sentence syntax.
        locality=np.zeros((len(arrays['labels']),4),dtype=np.float32)
        parser_info=None
    elif args.locality_scope=='full':
        locality,parser_info=full_sentence_dlt(args.processed,arrays['contexts'],vocabulary,cache,manifest,args.parser_model,args.parser_processes)
    else:
        locality,parser_info = local_dlt(arrays['contexts'],vocabulary,cache,args.parser_model)
    if parser_info is not None:
        save_json(out/'parser_provenance.json',parser_info)
    if args.workers>1 and args.fold_ids is None:
        # Independent folds; spawn avoids forking the native parser/Torch runtimes.
        from copy import copy
        batches=np.array_split(np.arange(args.folds),min(args.workers,args.folds))
        results=[]
        with ProcessPoolExecutor(max_workers=len(batches),mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[]
            for batch in batches:
                worker=copy(args)
                worker.workers=1
                worker.fold_ids=batch.tolist()
                futures.append(pool.submit(run,worker))
            for future in as_completed(futures):
                results.extend(future.result())
                print(f'Fold worker completed; collected {len(results)} results',flush=True)
        if stage=='lexical':
            save_json(out/'lexical_stage.json',{'completed_fits':len(results),'stage':'lexical only; full experiment not yet complete'})
            print(f'Lexical stage completed: {len(results)} fits',flush=True)
            return {'stage':'lexical','completed_fits':len(results)}
        return finish(results,manifest,settings,out)
    lm_folds = np.array([group_map[str(int(g))] for g in lm_data['lm_groups']], dtype=np.uint8)
    x_context = context_matrix(arrays['contexts']) if 'hash' in args.models else None
    present = np.column_stack([arrays['contexts'][:,1]!=0,arrays['contexts'][:,2]!=1]).astype(np.float32)
    labels,results = arrays['labels'],[]
    for fold in (range(args.folds) if args.fold_ids is None else args.fold_ids):
        train_fold = folds!=fold
        lm = TrigramSurprisal(len(vocabulary)).fit(lm_data['lm_trigrams'][lm_folds!=fold])
        surprisal = lm.transform(lm_data['queries'])
        surprisal *= present
        numeric = np.column_stack([surprisal,locality,present])
        timing = timing_matrix(arrays['durations'])
        raw = np.column_stack([numeric,timing])
        scaler = StandardScaler().fit(raw[train_fold])
        scaled = scaler.transform(raw).astype(np.float32)
        save_json(out/f'features_fold{fold:02d}.json', {
            'fold':fold,'training_candidates':int(train_fold.sum()),
            'lm_training_ngrams':int((lm_folds!=fold).sum()),'lm_test_ngrams_excluded':int((lm_folds==fold).sum()),
            'lm_fitted_vocabulary':lm.fitted_vocabulary_size,'smoothing':.1,
            'feature_names':FEATURE_NAMES+['left_duration','right_duration','left_log_duration','right_log_duration','left_duration_available','right_duration_available'],
            'training_mean':scaler.mean_.tolist(),'training_scale':scaler.scale_.tolist()})
        for view in args.views:
            if stage=='lexical' and view not in ['intercept','surprisal']:
                continue
            columns = feature_columns(view)
            if view=='psych_timing':
                columns += list(range(8,raw.shape[1]))
            x = scaled[:,columns].copy() if columns else np.zeros((len(labels),1),dtype=np.float32)
            hashed = sparse.hstack([x_context,sparse.csr_matrix(x)],format='csr',dtype=np.float32) if x_context is not None and view!='intercept' else None
            for model in args.models:
                if view=='intercept' and model!='glmm':
                    continue
                name = f'{model}_{view}'
                for task in args.tasks:
                    path = out/f'{name}_{task}_fold{fold:02d}.json'
                    if args.resume and path.exists():
                        results.append(json.loads(path.read_text()))
                        continue
                    mask,y,names = task_labels(labels,task)
                    train,test = np.flatnonzero(train_fold&mask),np.flatnonzero(~train_fold&mask)
                    assert not np.intersect1d(arrays['groups'][train],arrays['groups'][test]).size
                    began = time.monotonic()
                    diagnostics = {}
                    if model=='glmm':
                        predicted,diagnostics = fit_glmm(x,y,arrays['contexts'][:,1],train,test,len(names),
                            seed=args.seed+fold,epochs=args.epochs,batch_size=args.batch_size,
                            lr=args.glmm_lr,min_count=args.random_min_count)
                    else:
                        counts = np.bincount(y[train], minlength=len(names))
                        weights = {i:len(train)/(len(names)*max(1,int(c))) for i,c in enumerate(counts)}
                        estimator = SGDClassifier(loss='log_loss',penalty='l2',alpha=args.alpha,
                            max_iter=args.epochs,tol=None,average=True,random_state=args.seed+fold,class_weight=weights,n_jobs=args.threads)
                        matrix = hashed if model=='hash' else x
                        estimator.fit(matrix[train],y[train])
                        predicted = estimator.predict(matrix[test])
                        if model=='logistic':
                            diagnostics = {'coefficient_names':[FEATURE_NAMES[i] if i<8 else f'timing_{i-8}' for i in columns],
                                           'coefficients':estimator.coef_.tolist(),'intercepts':estimator.intercept_.tolist()}
                    record = {'view':name,'fold':fold,'task':task,'train_examples':len(train),
                              'train_class_counts':np.bincount(y[train],minlength=len(names)).tolist(),
                              'natural_prevalence':metrics(y[test],predicted,names),
                              'seconds':time.monotonic()-began,'diagnostics':diagnostics}
                    if task!='multiclass':
                        selected = balanced_test_indices(y[test],args.seed+fold)
                        record['balanced_test'] = metrics(y[test][selected],predicted[selected],names)
                    save_json(path,record)
                    results.append(record)
                    print(f'{name} {task} fold {fold+1}/{args.folds}: accuracy {record["natural_prevalence"]["accuracy"]:.4f}, macro F1 {record["natural_prevalence"]["macro_f1"]:.4f} ({record["seconds"]:.1f}s)',flush=True)
                    prefixes=tuple(f'{v}_{t}_fold' for v in settings['views'] for t in args.tasks)
                    completed=sum(p.name.startswith(prefixes) for p in out.glob('*_fold*.json'))
                    save_json(out/'progress.json',{'completed_fits':completed,'expected_fits':len(settings['views'])*len(args.tasks)*args.folds,'last_completed':path.name})
    if args.fold_ids is not None:
        return results
    if stage=='lexical':
        save_json(out/'lexical_stage.json',{'completed_fits':len(results),'stage':'lexical only; full experiment not yet complete'})
        return {'stage':'lexical','completed_fits':len(results)}
    return finish(results,manifest,settings,out)


def finish(results,manifest,settings,out):
    report=aggregate(results,manifest,settings,out)
    parser_info=json.loads((out/'parser_provenance.json').read_text())
    report['notes'] = ['All lexical rows; same ten conversation folds as the existing baseline.',
        'Candidate word excluded, including for fluent targets; source labels define fluent contexts.',
        'Lexical trigram counts/vocabulary and feature scalers use training conversations only.',
        'DLT parse scope: '+parser_info['scope'],
        'Syntactic PCFG surprisal is unavailable and is not replaced by lexical surprisal.',
        'Only psych_timing uses existing transcript timestamps; no audio or phones are read.',
        'GLMM uses Gaussian variational OvR random intercepts, not lme4 frequentist estimation.',
        f'{settings["epochs"]} fixed epochs; no test-fold model selection or significance/convergence claim.']
    save_json(out/'summary.json',report)
    print(f'Completed {len(results)} full-corpus fits: {out}',flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed',type=Path,default=Path('data/processed/swb_tokens.jsonl.gz'))
    parser.add_argument('--cache',type=Path,default=Path('data/classification/full'))
    parser.add_argument('--feature-cache',type=Path,default=Path('data/classification/psycholinguistic'))
    parser.add_argument('--out',type=Path,default=Path('results/classification/psycholinguistic_full_sentence'))
    parser.add_argument('--fold-manifest',type=Path,default=Path('results/classification/full/settings.json'))
    parser.add_argument('--parser-model',default='en_core_web_sm')
    parser.add_argument('--locality-scope',choices=['full','local'],default='full')
    parser.add_argument('--parser-processes',type=int,default=4)
    parser.add_argument('--models',nargs='+',choices=['hash','logistic','glmm'],default=['hash','logistic','glmm'])
    parser.add_argument('--views',nargs='+',choices=['intercept','surprisal','psych','psych_timing'],default=['intercept','surprisal','psych','psych_timing'])
    parser.add_argument('--tasks',nargs='+',choices=['binary','multiclass','filler','reparandum'],default=['binary','multiclass','filler','reparandum'])
    parser.add_argument('--folds',type=int,default=10)
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--alpha',type=float,default=1e-6)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--stage',choices=['all','lexical'],default='all')
    parser.add_argument('--fold-ids',nargs='+',type=int)
    parser.add_argument('--batch-size',type=int,default=8192)
    parser.add_argument('--glmm-lr',type=float,default=.01)
    parser.add_argument('--random-min-count',type=int,default=30)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args(argv)
    if args.folds<2 or args.epochs<1:
        parser.error('At least two folds and a positive epoch count are required')
    if args.workers<1 or args.parser_processes<1 or (args.fold_ids is not None and
        (len(set(args.fold_ids))!=len(args.fold_ids) or any(f<0 or f>=args.folds for f in args.fold_ids))):
        parser.error('Positive worker counts and unique fold IDs within the requested folds are required')
    return run(args)
