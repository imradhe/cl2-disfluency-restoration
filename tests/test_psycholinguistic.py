"""Leakage, probabilistic, and full-run coverage checks for the new features."""
import copy
import json

import numpy as np
import torch

from disfluency.classification import prepare
from disfluency.data import write_jsonl
from disfluency.psycholinguistic import (NumericWordGLMM, TrigramSurprisal,
    fit_glmm, full_sentence_dlt, local_dlt, main, prepare_lm, utterance_lm_rows)


def tokens(words, labels=None):
    return [dict(raw=w,spoken=w,label=(labels or ['O']*len(words))[i],kind='WORD',
                 start=i*.2,end=(i+1)*.2,utt='u') for i,w in enumerate(words)]


def test_candidate_word_never_enters_lm_queries_or_context():
    vocab = {w:i for i,w in enumerate(['<bos>','<eos>','i','like','old','new','tea'])}
    original = tokens(['i','like','old','tea'])
    changed = tokens(['i','like','new','tea'])
    qa,_,ca = utterance_lm_rows(original,vocab)
    qb,_,cb = utterance_lm_rows(changed,vocab)
    assert np.array_equal(qa[2],qb[2])
    assert np.array_equal(ca[2],cb[2])
    # Right-word surprisal conditions on the left two words, never the candidate.
    assert qa[2,1].tolist()==[vocab['i'],vocab['like'],vocab['tea']]
    assert vocab['old'] not in qa[2]


def test_surprisal_is_conditional_probability_with_train_only_oov():
    training = np.array([[0,0,2],[0,0,2],[0,2,3],[2,3,1]],dtype=np.int32)
    lm = TrigramSurprisal(6).fit(training)
    # Training vocabulary: words 2/3, EOS, UNK. Word 4 is absent.
    assert lm.fitted_vocabulary_size==4
    assert not lm.known[4]
    before = lm.counts.copy()
    query = np.array([[0,0,2],[0,0,4],[4,4,5]])
    actual = lm.transform(query)
    expected = -np.log([(2+.1)/(2+.1*4),.1/(2+.1*4),1/4])
    assert np.allclose(actual,expected)
    assert np.array_equal(lm.counts,before)
    assert not lm.known[4]


def test_locality_boundaries_and_repeated_contexts(tmp_path):
    vocabulary = ['<bos>','<eos>','my','dog','likes','sausage']
    contexts = np.array([[2,3,4,5],[2,3,4,5],[0,0,4,1],[0,0,1,1]],dtype=np.int32)
    values,metadata = local_dlt(contexts,vocabulary,tmp_path,'en_core_web_sm',batch_size=2)
    assert np.array_equal(values[0],values[1])
    assert np.all(values[0]>=1)
    assert np.array_equal(values[2,[0,2]],[0,0])
    assert np.array_equal(values[3],[0,0,0,0])
    assert 'target-hidden' in metadata['scope']
    loaded,_ = local_dlt(contexts,vocabulary,tmp_path,'en_core_web_sm')
    assert np.array_equal(values,loaded)


def test_glmm_unseen_word_uses_population_not_untrained_group_mean():
    model = NumericWordGLMM(2,2,3)
    with torch.no_grad():
        model.head.weight.zero_(); model.head.bias.zero_()
        model.random_mean[0].fill_(1000)
    x = torch.zeros(2,2)
    probability = model(x,torch.tensor([0,0]))
    assert torch.allclose(probability,torch.full_like(probability,.5),atol=1e-6)
    assert torch.isfinite(model.losses(x,torch.tensor([0,1]),torch.tensor([0,1]))).all()


def test_full_sentence_parse_excludes_fluent_candidate_identity(tmp_path):
    def extract(name,candidate):
        source=tmp_path/(name+'.jsonl.gz')
        write_jsonl(source,[dict(sid='s',conv='2001',tokens=tokens(['my','dog',candidate,'tea']))])
        arrays,manifest=prepare(source,tmp_path/(name+'_cache'))
        vocabulary=json.loads((tmp_path/(name+'_cache')/'vocabulary.json').read_text())
        features=tmp_path/(name+'_features');features.mkdir()
        value,metadata=full_sentence_dlt(source,arrays['contexts'],vocabulary,features,manifest,'en_core_web_sm',processes=1)
        assert metadata['candidate_word_hidden']
        return value.copy()
    a=extract('a','likes');b=extract('b','hates')
    assert np.array_equal(a[2],b[2])
    assert np.array_equal(a[0,[0,2]],[0,0])
    assert np.array_equal(a[-1,[1,3]],[0,0])


def test_glmm_learns_fixed_effect_and_never_trains_test_rows():
    torch.set_num_threads(2)
    x = np.tile(np.array([[-1.],[1.]],dtype=np.float32),(40,1))
    y = np.tile(np.array([0,1],dtype=np.uint8),40)
    groups = np.zeros(80,dtype=np.int32)
    train,test = np.arange(60),np.arange(60,80)
    prediction,diagnostics = fit_glmm(x,y,groups,train,test,2,seed=42,epochs=15,batch_size=16,lr=.05,min_count=30)
    assert np.array_equal(prediction,y[test])
    assert all(row['examples_seen']==len(train) for row in diagnostics['history'])


def test_tiny_complete_run_uses_shared_folds_and_covers_every_row(tmp_path):
    sides = [dict(sid=f's{i}',conv=str(2000+i),side='A',tokens=tokens(
        ['i','um','like','tea'],['O','FILLER_HESITATION','O','O'])) for i in range(4)]
    source = tmp_path/'tokens.jsonl.gz'
    write_jsonl(source,sides)
    cache,out = tmp_path/'full',tmp_path/'results'
    arrays,manifest = prepare(source,cache)
    from disfluency.embedding_classification import conversation_folds
    _,mapping = conversation_folds(arrays['groups'],arrays['labels'],2)
    fold_path = tmp_path/'folds.json'
    fold_path.write_text(json.dumps({'folds':2,'groups':mapping}))
    args = ['--processed',str(source),'--cache',str(cache),'--feature-cache',str(tmp_path/'psy'),
        '--out',str(out),'--fold-manifest',str(fold_path),'--folds','2','--epochs','1','--workers','2',
        '--tasks','binary','--models','hash','logistic','glmm','--views','surprisal','psych','psych_timing','--locality-scope','local']
    lexical=main(args+['--stage','lexical'])
    assert lexical=={'stage':'lexical','completed_fits':6}
    assert not (out/'summary.json').exists()
    report = main(args+['--resume'])
    assert report['complete']
    assert len(report['summary'])==9
    assert report['settings']['groups']==mapping
    for row in report['summary']:
        assert row['folds']==2
        assert row['test_examples_total']==16
        assert sum(c['support'] for c in row['natural_prevalence']['per_class'].values())==16
    # Resume is deterministic and does not replace completed fold results.
    result_path = out/'glmm_psych_binary_fold00.json'
    before = result_path.read_bytes()
    main(args+['--resume'])
    assert result_path.read_bytes()==before
