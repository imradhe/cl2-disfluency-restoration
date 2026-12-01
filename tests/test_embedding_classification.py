import json

import numpy as np
import pytest
import torch

from disfluency.embedding_classification import (
    FoldVocabulary, TextContextClassifier, WordContextClassifier, fit_model,
    initial_vectors, load_checkpoint, main, predict_model, save_checkpoint,
    classification_losses,
)


def training_data():
    vocabulary = ['<bos>', '<eos>', 'i', 'go', 'you', 'home', 'test_only']
    contexts = np.asarray([[0,2,3,1], [0,4,5,1]]*12+[[0,6,5,1]], dtype=np.int32)
    labels = np.asarray([0,1]*12+[1])
    train = np.arange(24)
    fold_vocab = FoldVocabulary().fit(contexts,train,vocabulary)
    return vocabulary,contexts,labels,train,fold_vocab


@pytest.mark.parametrize('frozen', [True,False])
@pytest.mark.parametrize('header', [True,False])
def test_static_gradients_train_vocabulary_and_reload(tmp_path,frozen,header):
    torch.set_num_threads(2)
    vocabulary,contexts,y,train,fold_vocab = training_data()
    assert fold_vocab.mapping[6] == 0
    assert 'test_only' not in fold_vocab.words
    path = tmp_path/'vectors.txt'
    path.write_text(('3 3\n' if header else '')+'i 1 0 0\ngo 0 1 0\nyou 0 0 1\n')
    weights,info = initial_vectors(fold_vocab.words,64,42,path)
    assert weights.shape == (len(fold_vocab.words),3)
    assert info['matched_words'] == 3
    model = WordContextClassifier(weights,2,hidden=8,frozen=frozen)
    audit = fit_model(model,contexts,y,train,vocabulary,fold_vocab,epochs=2,batch_size=8)
    assert audit['encoder_changed'] is (not frozen)
    assert audit['embedding_weights_changed'] is (not frozen)
    assert all(h['examples_seen']==len(train) for h in audit['history'])
    prediction = predict_model(model,contexts,np.arange(len(y)),vocabulary,fold_vocab)
    metadata = {'model':{'kind':'static','dimension':3,'classes':2,'hidden':8,'frozen':frozen}}
    save_checkpoint(model,tmp_path/'model',fold_vocab,metadata)
    restored,vocab,_ = load_checkpoint(tmp_path/'model')
    assert np.array_equal(prediction,predict_model(restored,contexts,np.arange(len(y)),vocabulary,vocab))


def tiny_pretrained_encoder(path,sentence=False):
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    words = ['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','i','go','you','home','bos','eos','<','>']
    backend = Tokenizer(WordPiece({w:i for i,w in enumerate(words)},unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',pad_token='[PAD]',
                                        cls_token='[CLS]',sep_token='[SEP]',mask_token='[MASK]')
    tokenizer.save_pretrained(path)
    BertModel(BertConfig(vocab_size=len(words),hidden_size=16,num_hidden_layers=1,
                         num_attention_heads=2,intermediate_size=24,max_position_embeddings=128)).save_pretrained(path)
    if sentence:
        pytest.importorskip('sentence_transformers')
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.sentence_transformer.modules import Transformer, Pooling, Normalize
        transformer = Transformer(str(path),max_seq_length=128)
        encoder = SentenceTransformer(modules=[transformer,Pooling(16),Normalize()])
        encoder.save_pretrained(path/'sentence')
        return path/'sentence'
    return path


@pytest.mark.parametrize('kind', ['transformer','sentence'])
@pytest.mark.parametrize('frozen', [True,False])
def test_text_encoders_update_and_reload_complete_pooling_model(tmp_path,kind,frozen):
    torch.set_num_threads(2)
    path = tiny_pretrained_encoder(tmp_path/'source',kind=='sentence')
    vocabulary,contexts,y,train,_ = training_data()
    model = TextContextClassifier(path,2,kind=kind,hidden=8,frozen=frozen)
    audit = fit_model(model,contexts,y,train,vocabulary,None,epochs=1,batch_size=8,encoder_lr=.001)
    assert audit['encoder_changed'] is (not frozen)
    assert audit['embedding_weights_changed'] is (not frozen)
    prediction = predict_model(model,contexts,np.arange(len(y)),vocabulary,None)
    metadata = {'model':{'kind':kind,'classes':2,'hidden':8,'frozen':frozen,'max_length':128}}
    save_checkpoint(model,tmp_path/'saved',None,metadata)
    restored,_,_ = load_checkpoint(tmp_path/'saved')
    assert np.array_equal(prediction,predict_model(restored,contexts,np.arange(len(y)),vocabulary,None))


def test_full_runner_fold_coverage_resume_and_shared_initialization(tmp_path,monkeypatch):
    from disfluency import embedding_classification as ec
    from disfluency.data import write_jsonl
    source = tmp_path/'source.jsonl.gz'
    def token(word,label):
        return {'utt':'u','spoken':word,'raw':word,'kind':'WORD','label':label}
    write_jsonl(source,[{'conv':conv,'tokens':[token('i','O'),token('um','FILLER_HESITATION'),
                                             token('go','O'),token('go','REPETITION')]}
                       for conv in range(4)])
    arguments = ['--processed',str(source),'--cache',str(tmp_path/'cache'),
                 '--out',str(tmp_path/'results'),'--folds','2','--epochs','1',
                 '--batch-size','4','--hidden','8','--dimension','4']
    main(arguments+['--fold-ids','0'])
    report = json.loads((tmp_path/'results/summary.json').read_text())
    assert report['complete'] is False
    main(arguments+['--resume','--fit-final','--checkpoints',str(tmp_path/'final')])
    report = json.loads((tmp_path/'results/summary.json').read_text())
    assert report['complete'] is True
    final = json.loads((tmp_path/'results/final_models.json').read_text())
    assert len(final) == 8
    assert all(r['train_examples'] == 16 for r in final if r['task'] in ['binary','multiclass'])
    restored,vocab,metadata = load_checkpoint(tmp_path/'final/full_random_updated_multiclass')
    assert metadata['evaluation'].startswith('none;')
    assert vocab is not None and restored.encoder.weight.requires_grad
    assert report['settings']['sample_limit'] is None
    for row in report['summary']:
        if row['task'] in ['binary','multiclass']:
            assert row['test_examples_total'] == 16
    a = json.loads((tmp_path/'results/random_frozen_binary_fold00.json').read_text())
    b = json.loads((tmp_path/'results/random_updated_binary_fold00.json').read_text())
    assert a['training']['encoder_sha256_before'] == b['training']['encoder_sha256_before']
    assert a['training']['head_sha256_before'] == b['training']['head_sha256_before']
    def should_not_fit(*args,**kwargs):
        pytest.fail('Resume attempted to refit a completed fold')
    monkeypatch.setattr(ec,'fit_model',should_not_fit)
    main(arguments+['--resume'])


def test_vector_header_dimension_validation(tmp_path):
    path = tmp_path/'bad.vec'
    path.write_text('2 3\ni 1 0\n')
    with pytest.raises(ValueError,match='Invalid vector'):
        initial_vectors(['<unk>','i'],3,42,path)


@pytest.mark.parametrize('classifier',['logistic','multinomial','svm','mlp'])
def test_each_classifier_learns_separable_contexts_and_reloads(tmp_path,classifier):
    torch.set_num_threads(2)
    vocabulary,contexts,y,train,fold_vocab = training_data()
    weights,_ = initial_vectors(fold_vocab.words,8,42)
    torch.manual_seed(42)
    model = WordContextClassifier(weights,2,hidden=8,frozen=True,dropout=0,classifier=classifier)
    fit_model(model,contexts,y,train,vocabulary,fold_vocab,epochs=20,batch_size=8,head_lr=.03)
    prediction = predict_model(model,contexts,train,vocabulary,fold_vocab)
    assert np.array_equal(prediction,y[train])
    metadata = {'model':{'kind':'random','dimension':8,'classes':2,'hidden':8,
                         'frozen':True,'classifier':classifier}}
    save_checkpoint(model,tmp_path/'model',fold_vocab,metadata)
    loaded,vocab,_ = load_checkpoint(tmp_path/'model')
    assert np.array_equal(predict_model(loaded,contexts,train,vocabulary,vocab),prediction)


def test_classifier_losses_have_distinct_margin_and_probability_semantics():
    y = torch.tensor([0])
    confident = torch.tensor([[2.,-2.]],requires_grad=True)
    assert classification_losses(confident,y,'svm').item()==0
    assert classification_losses(confident,y,'logistic').item()>0
    assert classification_losses(confident,y,'multinomial').item()>0
    assert torch.allclose(classification_losses(confident+3,y,'multinomial'),
                          classification_losses(confident,y,'multinomial'))
    assert not torch.allclose(classification_losses(confident+3,y,'logistic'),
                              classification_losses(confident,y,'logistic'))


def test_glmm_learns_group_effects_with_identical_zero_fixed_features_and_reloads(tmp_path):
    from disfluency.mixed import VariationalWordGLMM, group_mapping
    torch.set_num_threads(2)
    vocabulary,contexts,y,train,fold_vocab = training_data()
    mapping = group_mapping(contexts,train,fold_vocab,min_count=2)
    model = VariationalWordGLMM(np.zeros((len(fold_vocab.words),3),np.float32),2,mapping)
    audit = fit_model(model,contexts,y,train,vocabulary,fold_vocab,epochs=20,batch_size=8,head_lr=.03)
    assert audit['encoder_changed'] is False
    assert audit['diagnostics']['posterior_mean_abs_max']>.1
    assert model.regularization(len(train))>0
    assert np.array_equal(predict_model(model,contexts,train,vocabulary,fold_vocab),y[train])
    blind = torch.as_tensor(fold_vocab.transform(contexts[-1:]))
    before = model(blind).detach()
    with torch.no_grad():
        model.random_mean[0].fill_(100.)
    assert torch.allclose(before,model(blind))  # Unseen groups use population effects.
    metadata = {'model':{'kind':'static','dimension':3,'classes':2,'hidden':8,
                         'frozen':True,'classifier':'glmm'}}
    save_checkpoint(model,tmp_path/'mixed',fold_vocab,metadata)
    loaded,vocab,_ = load_checkpoint(tmp_path/'mixed')
    assert np.array_equal(predict_model(loaded,contexts,train,vocabulary,vocab),y[train])


def test_interrupted_training_resumes_optimizer_order_and_dropout_exactly(tmp_path,monkeypatch):
    from disfluency import embedding_classification as ec
    vocabulary,contexts,y,train,fold_vocab = training_data()
    weights,_ = initial_vectors(fold_vocab.words,8,42)
    def make():
        torch.manual_seed(123)
        return WordContextClassifier(weights.copy(),2,hidden=8,frozen=False)
    reference = make()
    fit_model(reference,contexts,y,train,vocabulary,fold_vocab,epochs=2,batch_size=8,seed=42)
    path = tmp_path/'training.pt'
    original_save = ec.atomic_torch_save
    def interrupt(value,path):
        original_save(value,path)
        if value['global_step']==2:
            raise RuntimeError('simulated interruption')
    interrupted = make()
    monkeypatch.setattr(ec,'atomic_torch_save',interrupt)
    with pytest.raises(RuntimeError,match='simulated interruption'):
        fit_model(interrupted,contexts,y,train,vocabulary,fold_vocab,epochs=2,batch_size=8,seed=42,
                  state_path=path,checkpoint_every=2)
    monkeypatch.setattr(ec,'atomic_torch_save',original_save)
    resumed = make()
    fit_model(resumed,contexts,y,train,vocabulary,fold_vocab,epochs=2,batch_size=8,seed=42,
              state_path=path,checkpoint_every=2,resume_state=True)
    assert all(torch.equal(value,resumed.state_dict()[name]) for name,value in reference.state_dict().items())
    complete = make()
    audit = fit_model(complete,contexts,y,train,vocabulary,fold_vocab,epochs=2,batch_size=8,seed=42,
                      state_path=path,resume_state=True)
    assert len(audit['history'])==2
    assert all(torch.equal(value,complete.state_dict()[name]) for name,value in reference.state_dict().items())


def test_portable_resume_restores_saved_weights_but_rejects_changed_recipe(tmp_path):
    vocabulary,contexts,y,train,fold_vocab = training_data()
    weights,_ = initial_vectors(fold_vocab.words,8,42)
    def make(seed):
        torch.manual_seed(seed)
        return WordContextClassifier(weights.copy(),2,hidden=8,frozen=False)
    path = tmp_path/'portable.pt'
    original = make(123)
    fit_model(original,contexts,y,train,vocabulary,fold_vocab,epochs=1,batch_size=8,state_path=path)
    with pytest.raises(ValueError,match='does not match'):
        fit_model(make(456),contexts,y,train,vocabulary,fold_vocab,epochs=1,batch_size=8,
                  state_path=path,resume_state=True)
    restored = make(456)
    fit_model(restored,contexts,y,train,vocabulary,fold_vocab,epochs=1,batch_size=8,
              state_path=path,resume_state=True,portable_resume=True)
    assert all(torch.equal(value,restored.state_dict()[name]) for name,value in original.state_dict().items())
    with pytest.raises(ValueError,match='does not match'):
        fit_model(make(456),contexts,y,train,vocabulary,fold_vocab,epochs=1,batch_size=8,head_lr=.002,
                  state_path=path,resume_state=True,portable_resume=True)
