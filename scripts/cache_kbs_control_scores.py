"""Cache top-four margin scores for fixed models. No optimization or selection."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import sys
import time
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_major_revision_sealed import (primary_runs, DATA, RUNS, RAW, SEEDS,
    NEW_DRAWS, HARD, SOFT, BCE, BEST, OUTPUT as PREVIOUS, label_matrix)

STUDY = RUNS/'phase4_kbs_controls'
CACHE = STUDY/'stability'/'scores'
DRAWS = (*SEEDS, *NEW_DRAWS)
READ = lambda p: json.loads(Path(p).read_text())


def model_path(draw, arm):
    if arm == 'Z':
        return STUDY/'ablation'/f's{draw}'
    variant = {'H': HARD, 'A': SOFT, 'B': BCE+'1.0' if draw in SEEDS else BEST}[arm]
    return primary_runs()[draw, 'b05', variant]


def cache_path(draw, arm, split):
    return CACHE/f'{draw}_{arm}_{split}.npz'


def file_hash(path):
    with open(path, 'rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def load_docs(split):
    from src.train import evaluation_data
    e = {'public': 'dev_clean_499', 'paid': 'audit_split_dev', 'test': 'test_sealed'}[split]
    args = SimpleNamespace(data_dir=DATA, raw_dir=RAW, dev_track='audit_split_dev', eval_split=e)
    documents, _ = evaluation_data(args, e)
    assert len(documents) == {'public':499,'paid':29,'test':500}[split]
    return documents


def ordered_hash(docs):
    return hashlib.sha256(json.dumps(docs, sort_keys=True).encode()).hexdigest()


def build(split, draw_arms, device):
    import torch
    from src.train import dataset, forward, microbatch
    from src.data import canonical_pairs, load_rel2id
    from scripts.run_final_sealed_eval import load_frozen_model
    docs = load_docs(split)
    digest = ordered_hash(docs)
    rel2id = load_rel2id(DATA/'rel2id.json')
    frozen = READ(PREVIOUS/'frozen_paid_dev.json')['identity']
    if split == 'paid':
        assert digest == frozen['paid_dev_sha256']
    gold = []
    for d in docs:
        pairs = canonical_pairs(len(d['vertexSet']))
        gold.append(label_matrix(d, pairs, rel2id, (len(pairs),96)))
    n_gold = np.array([int(a.sum()) for a in gold])
    row_ptr = np.cumsum([0]+[len(a) for a in gold])
    targets = np.concatenate(gold)
    ids = np.repeat(np.arange(len(docs)),np.diff(row_ptr)*4).astype(np.int16)
    model = None
    for draw, arm in draw_arms:
        dest = cache_path(draw,arm,split)
        directory = model_path(draw,arm)
        start = time.monotonic()
        checkpoint = directory/'best.pt'
        cfg = READ(directory/'config.json')
        assert cfg['select_last'] and cfg['audit_seed']==draw and cfg['budget']==0.05
        assert cfg['max_pred_per_pair']==4 and cfg['max_updates']==724
        assert not set(cfg['audited_ids']) & {d.get('doc_id') for d in docs}
        if arm == 'Z':
            from scripts.run_kbs_ablation import compare
            compare(READ(model_path(draw,'A')/'config.json'), cfg)
            assert READ(directory/'metrics.json')['updates']==724
            sha = file_hash(checkpoint)
        else:
            sha = frozen['checkpoint_sha256'][str(directory.relative_to(RUNS))]
        if dest.exists():
            with np.load(dest, allow_pickle=False) as cached:
                assert str(cached['checkpoint']) == sha and str(cached['data_hash']) == digest
            continue
        print('Preparing',dest.name,flush=True)
        if arm != 'Z':
            assert file_hash(checkpoint)==sha
        reused = draw in SEEDS and arm in ('A','H')
        if reused:
            label = f'roberta_b05_{HARD if arm=="H" else SOFT}_s{draw}'
            archive = (RUNS/'final_sealed_test_matched_ablations'/'margins' if split=='test'
                       else PREVIOUS/'paid_dev_prospective'/('dev_clean_499' if split=='public' else 'paid_dev_29'))
            meta = READ(archive/(label+'.json'))
            assert meta['checkpoint_sha256']==sha and meta['pair_order']=='canonical_pairs'
            if split=='test':
                assert meta['sealed_sha256']==READ(DATA/'test_sealed_meta.json')['sha256']
            else:
                for file, expected in meta['inputs'].items():
                    assert file_hash(ROOT/file)==expected
            margins = np.load(archive/(label+'.npy'), mmap_mode='r')
            assert margins.shape==targets.shape and margins.dtype==np.float32
            # For archived margin matrices use top-k on each canonical document.
            top = np.concatenate([torch.as_tensor(np.array(margins[i:j]),device=device).topk(4,dim=1).indices.cpu().numpy()
                                  for i,j in zip(row_ptr,row_ptr[1:])])
            scores = np.take_along_axis(margins,top,axis=1)
        else:
            if model is None:
                model,tok,args,first = load_frozen_model(checkpoint,rel2id,device,False)
                model.eval()
                encoded = dataset(docs,tok,rel2id,args,'rev')
                fields = ('input_ids','attention_mask','entity_pos','hts','num_pairs')
                batches = [{k:batch[k] for k in fields} for i in range(len(docs))
                           for batch in (microbatch(encoded,i),)]
            else:
                for k in ('model_name_or_path','max_seq_length','rel2id','max_pred_per_pair'):
                    assert cfg[k] == first[k]
                saved = torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
                assert saved['update']==724
                model.load_state_dict(saved['model'])
                del saved
            blocks, indices = [], []
            with torch.inference_mode():
                for batch in batches:
                    logits = forward(model,batch,args,bf16=False)['logits'].float()
                    vals, idx = logits[:,1:].topk(4,dim=1)
                    blocks.append((vals-logits[:,:1]).cpu().numpy())
                    indices.append(idx.cpu().numpy())
            scores,top = np.concatenate(blocks),np.concatenate(indices)
        assert np.isfinite(scores).all() and scores.shape == (len(targets),4)
        correct = np.take_along_axis(targets,top,axis=1)
        with dest.with_suffix('.part').open('wb') as f:
            np.savez(f, scores=scores.ravel(), correct=correct.ravel(), doc=ids, gold=n_gold,
                     relation=top.astype(np.uint8).ravel()+1, rows=row_ptr, checkpoint=sha, data_hash=digest,
                     archived=reused)
        dest.with_suffix('.part').replace(dest)
        print('Saved',dest.name,'in %.1fs'%(time.monotonic()-start), 'reused',reused,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--splits',nargs='+',choices=['test','public','paid'],default=['paid','public','test'])
    parser.add_argument('--draws',nargs='+',type=int,default=DRAWS)
    parser.add_argument('--arms',nargs='+',choices=list('HABZ'),default=list('HAB'))
    options = parser.parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    jobs = [(draw,arm) for draw in options.draws for arm in options.arms]
    for split in options.splits:
        build(split,jobs,options.device)
