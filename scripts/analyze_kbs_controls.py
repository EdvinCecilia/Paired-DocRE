"""Follow the phase-4 plan. Select offsets from development files before test scoring.

python scripts/analyze_kbs_controls.py freeze
python scripts/analyze_kbs_controls.py test
python scripts/analyze_kbs_controls.py ablation
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cache_kbs_control_scores import (DRAWS, SEEDS, DATA, RAW, RUNS, STUDY, PREVIOUS,
                                      READ, cache_path, file_hash, model_path)
from scripts.eval_major_revision_sealed import operating_points

STABLE = STUDY/'stability'
FROZEN = STABLE/'selected.npz'
META = STABLE/'selected.json'
ORIG = READ(PREVIOUS/'frozen_paid_dev.json') if (PREVIOUS/'frozen_paid_dev.json').is_file() else None
IDENTITY = READ(PREVIOUS/'sealed_inputs.json') if (PREVIOUS/'sealed_inputs.json').is_file() else None
RULES = {'zero':'natural','f1':'delta_dev_f1','floor':'delta_dev_pmatch'}
ARMS = ('H','A','B')


def write(path, obj):
    text = json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + '\n'
    if path.is_file():
        if path.read_text() != text:
            raise ValueError('Existing result differs: '+str(path))
    else:
        temp = path.with_suffix('.tmp')
        temp.write_text(text)
        temp.replace(path)


def key(draw, arm):
    return str(model_path(draw,arm).relative_to(RUNS))


def check_plan():
    if ORIG is None or IDENTITY is None:
        raise FileNotFoundError(
            f"Missing prerequisite metadata under {PREVIOUS} "
            "(frozen_paid_dev.json / sealed_inputs.json); run eval_major_revision_sealed.py first."
        )
    plan_ref = Path(__file__).with_name('kbs_controls_plan.json')
    if not plan_ref.is_file():
        plan_ref = Path(__file__).resolve().parents[1] / 'manifests' / 'kbs_controls_plan.json'
    assert file_hash(STUDY/'plan.json') == (STUDY/'plan.sha256').read_text().split()[0]
    assert file_hash(STUDY/'plan.json') == file_hash(plan_ref)
    plan = READ(STUDY/'plan.json')
    assert tuple(plan['stability']['draws']) == DRAWS
    assert tuple(plan['ablation']['seeds']) == SEEDS
    assert hashlib.sha256(json.dumps(ORIG, sort_keys=True).encode()).hexdigest()==IDENTITY['frozen_paid_dev_sha256']
    return file_hash(STUDY/'plan.json')


def load(draw, arm, split):
    with np.load(cache_path(draw, arm, split), allow_pickle=False) as z:
        data = {k:z[k] for k in z.files}
    if arm != 'Z':
        assert str(data['checkpoint']) == ORIG['identity']['checkpoint_sha256'][key(draw, arm)]
    assert len(data['gold']) == {'public':499, 'paid':29, 'test':500}[split]
    assert data['scores'].shape == data['correct'].shape == data['doc'].shape
    assert np.isfinite(data['scores']).all()
    return data


def counts(data, delta=0):
    selected = data['scores'].astype(np.float64)>delta
    n = len(data['gold'])
    indices = data['doc']
    return np.stack([data['gold'], np.bincount(indices[selected], minlength=n),
                     np.bincount(indices[selected & data['correct']], minlength=n)], axis=1)


def samples():
    # Each block has its own fixed random stream. All models share its indices.
    rng = np.random.default_rng(0)
    return {
        'paid29': ('paid', np.arange(29)[None,:]),
        'public499': ('public', np.arange(499)[None,:]),
        'subsets': ('public', np.stack([rng.choice(499,29,replace=False) for _ in range(1000)])),
        'disjoint': ('public', np.random.default_rng(0).permutation(499)[:493].reshape(17,29)),
        'bootstrap': ('paid', np.random.default_rng(0).integers(0,29,(1000,29))),
    }


def freeze():
    from kbs_threshold_sweep import select_offsets
    plan_hash = check_plan()
    dev = samples()
    assert len(set(dev['disjoint'][1].ravel()))==493
    saved = {name+'_sample':x for name,(_,x) in dev.items()}
    metadata = {'plan':plan_hash, 'dev_files':{}, 'rng':np.__version__}
    corpus_hash = {}
    for i,draw in enumerate(DRAWS):
        for split in ('paid','public'):
            hard = load(draw, 'H', split)
            hard_counts = counts(hard)
            for arm in ARMS:
                z = load(draw,arm,split)
                assert np.array_equal(hard['gold'],z['gold'])
                assert corpus_hash.setdefault(split,str(z['data_hash'])) == str(z['data_hash'])
                path = cache_path(draw,arm,split)
                metadata['dev_files'][path.name] = file_hash(path)
                for name,(source,x) in dev.items():
                    if split != source:
                        continue
                    _,p,t = hard_counts[x].sum(axis=1).T
                    floor = t/np.maximum(1,p)
                    if arm == 'H':
                        saved[name+'_target_'+str(draw)]=floor
                    offsets = select_offsets(z['scores'],z['correct'],z['doc'],z['gold'],x,floor)
                    if name in ('paid29','public499'):
                        point = operating_points(z['scores'],z['correct'],int(z['gold'].sum()),floor[0])
                        if name=='paid29':
                            archived = ORIG['operating_points'][key(draw,arm)]
                            for method in RULES.values():
                                for metric in ('delta','precision','recall','f1','predicted_triples'):
                                    assert point[method][metric] == archived[method][metric], (draw,arm,method,metric,point[method],archived[method])
                        for policy in ('f1','floor'):
                            assert offsets[policy][0] == point[RULES[policy]]['delta']
                    for policy,values in offsets.items():
                        assert len(values)==len(x)
                        saved[f'{name}_{draw}_{arm}_{policy}'] = np.asarray(values,dtype='float64')
                print('Selected',draw,arm,split,flush=True)
    assert corpus_hash['paid']==ORIG['identity']['paid_dev_sha256']
    if FROZEN.exists():
        with np.load(FROZEN,allow_pickle=False) as z:
            assert set(z.files)==set(saved)
            for k,arr in saved.items():
                np.testing.assert_array_equal(z[k],arr)
    else:
        with FROZEN.with_suffix('.tmp').open('wb') as fp:
            np.savez_compressed(fp, **saved)
        FROZEN.with_suffix('.tmp').replace(FROZEN)
    metadata['selection_hash']=file_hash(FROZEN)
    metadata['split_hashes']=corpus_hash
    write(META,metadata)


def verify_test(z,draw,arm):
    src=READ(PREVIOUS/'models'/key(draw,arm)/'scores.json')
    assert src['identity']==IDENTITY
    archived=src['scores']['redocred_test']['operating_points']
    for rule in RULES.values():
        delta=ORIG['operating_points'][key(draw,arm)][rule]['delta']
        np.testing.assert_array_equal(counts(z,delta),archived[rule]['document_counts'],
                                      err_msg=f'{draw} {arm} {rule}')
    return archived


def scores_at(z, offsets):
    idx=np.argsort(z['scores'])[::-1]
    v=z['scores'][idx].astype(np.float64)
    hits=np.r_[0,np.cumsum(z['correct'][idx],dtype=np.int64)]
    num=np.searchsorted(-v,-offsets,side='left')
    total=z['gold'].sum()
    t=hits[num]
    return np.where(np.isfinite(offsets), 200*t/(total+num), np.nan)


def distribution(x):
    y=x[np.isfinite(x)]
    if len(y)==0:
        return None
    return dict(n=len(y),mean=float(y.mean()),median=float(np.median(y)),
                q025_q975=np.quantile(y,[.025,.975]).tolist(),min=float(y.min()),max=float(y.max()))


def score_frozen():
    meta=READ(META)
    assert meta['plan']==check_plan() and meta['selection_hash']==file_hash(FROZEN)
    for f,h in meta['dev_files'].items():
        assert file_hash(STABLE/'scores'/f)==h
    designs=samples()
    result={'selection_hash':meta['selection_hash'],'checks':{},'designs':{}}
    test_arrays={}
    test_hashes=set()
    with np.load(FROZEN,allow_pickle=False) as z:
        selected={k:z[k] for k in z.files}
    for draw in DRAWS:
        for arm in ARMS:
            z=load(draw,arm,'test')
            verify_test(z,draw,arm)
            test_hashes.add(str(z['data_hash']))
            result['checks'][f'{draw}_{arm}']=file_hash(cache_path(draw,arm,'test'))
            for name,(_,x) in designs.items():
                np.testing.assert_array_equal(x,selected[name+'_sample'])
                offsets=np.stack([np.zeros(len(x))]+[selected[f'{name}_{draw}_{arm}_{policy}']
                                                     for policy in ('f1','floor')])
                for policy,scores in zip(RULES,scores_at(z,offsets)):
                    test_arrays[f'{name}_{draw}_{arm}_{policy}']=scores
            print('Checked all original test counts for',draw,arm,flush=True)
    assert len(test_hashes)==1
    for name,(_,x) in designs.items():
        def matrix(arm, rule):
            return np.stack([test_arrays[f'{name}_{draw}_{arm}_{rule}'] for draw in DRAWS])
        zero, opt, floor=[matrix('A',r)-matrix('B',r) for r in RULES]
        assert np.all(zero>0)
        use=np.isfinite(floor).all(axis=0)
        both=(zero>0)&(floor<0)
        summary=dict(total=len(x), valid=int(use.sum()),mean_default=float(zero.mean()),
                     floor_gap=distribution(floor.mean(0)),f1_gap=distribution(opt.mean(0)),
                     shift=distribution((zero-floor).mean(0)),
                     mean_reversals=int((floor.mean(0)<0).sum()),
                     all_five_reversals=int(both.all(axis=0).sum()),
                     floor_ties=int((floor.mean(0)==0).sum()),
                     default_floor_by_draw=both.sum(axis=1).tolist(),
                     valid_by_draw=np.isfinite(floor).sum(axis=1).tolist(),
                     floor_gap_by_draw=[distribution(line) for line in floor],
                     f1_rule_B_wins=int((opt.mean(axis=0)<0).sum()),
                     dev_floor=distribution(100*np.stack([selected[f'{name}_target_{d}'] for d in DRAWS])),
                     hard_unavailable=int(np.isnan(matrix('H','floor')).sum()))
        result['designs'][name]=summary
        print(name,summary['valid'],summary['mean_reversals'],summary['all_five_reversals'],summary['floor_gap'])
    path=STABLE/'test_f1.npz'
    if not path.exists():
        np.savez_compressed(path,**test_arrays)
    with np.load(path,allow_pickle=False) as z:
        for k,v in test_arrays.items():
            np.testing.assert_array_equal(v,z[k])
    result['test_f1_hash']=file_hash(path)
    write(STABLE/'report.json',result)


def added_flags():
    from src.train import evaluation_data
    from src.data import load_rel2id, canonical_pairs
    rel=load_rel2id(DATA/'rel2id.json')
    docs, aligned=evaluation_data(SimpleNamespace(data_dir=DATA,raw_dir=RAW,eval_split='test_sealed'),'test_sealed')
    assert len(aligned)==443
    def triples(rows):
        return {(a['h'],a['t'],a['r']) for a in rows}
    old={d['title']:triples(d['orig_labels']) for d in aligned}
    added=[]
    support=[]
    for doc in docs:
        title=doc['title']
        pairs=canonical_pairs(len(doc['vertexSet']))
        plus=triples(doc['labels'])-old[title] if title in old else set()
        support.append(len(plus))
        a=np.zeros((len(pairs),97),bool)
        for h,t,r in plus:
            a[pairs.index((h,t)),rel[r]]=True
        added.append(a)
    assert sum(support)==9885
    return np.concatenate(added),np.asarray(support)


def ablation():
    from scripts.run_kbs_ablation import compare
    result={'plan':check_plan(),'seeds':{},'effects':{}}
    flags,support=added_flags()
    weights = np.random.default_rng(0).multinomial(500, np.full(500,1/500), 10000)
    weights = np.vstack([np.ones(500),weights])
    rows={}
    test_digests=set()
    for draw in SEEDS:
        original,control=[READ(model_path(draw,a)/'config.json') for a in ('A','Z')]
        compare(original,control)
        for arm, config in (('A',original),('Z',control)):
            folder = model_path(draw,arm)
            assert config['atgl_alpha']==8 and config['grad_accum']==8
            assert config['audited_train_docs']==117 and config['train_docs']==2895
            assert config['seed']==draw==config['audit_seed']
            assert config['select_last'] and config['max_updates']==724
            assert READ(folder/'metrics.json')['updates']==724
            history = READ(folder/'history.json')
            assert [ep['updates'] for ep in history]==[362,724]
            for ep in history:
                assert ep['clamp_rate']==0 and ep['mean_ctrl_u']>0
                np.testing.assert_allclose(ep['train_loss'],
                    ep['mean_r_a']+config['lambda_g']*ep['mean_ctrl_u'],rtol=1.e-5)
        result['seeds'][draw]={}
        for arm in ('A','Z','H'):
            z=load(draw,arm,'test')
            test_digests.add(str(z['data_hash']))
            if arm!='Z':
                expected=verify_test(z,draw,arm)['natural']['metrics']
            else:
                assert str(z['checkpoint'])==file_hash(model_path(draw,arm)/'best.pt')
            cc=counts(z)
            is_add=flags[np.arange(len(flags))[:,None],z['relation'].reshape(-1,4)].ravel()
            predicted=is_add & (z['scores']>0)
            assert np.all(z['correct'][predicted])
            ac=np.bincount(z['doc'][predicted],minlength=500)
            record=rows[f'{draw}_{arm}']=np.column_stack([cc,support,ac])
            g,p,t,n,a=(weights@record).T
            metrics={'f1':200*t/(g+p),'precision':100*t/p,'recall':100*t/g,'revised_only_recall':100*a/n}
            if arm!='Z':
                for k in metrics:
                    np.testing.assert_allclose(metrics[k][0],100*expected[k])
            rows[draw,arm]=metrics
            result['seeds'][draw][arm]={k:float(values[0]) for k,values in metrics.items()}
            result['seeds'][draw][arm]['checkpoint']=str(z['checkpoint'])
    assert len(test_digests)==1
    export={k:v for k,v in rows.items() if isinstance(k,str)}
    path=STUDY/'ablation'/'paired_counts.npz'
    if not path.exists():
        np.savez_compressed(path,**export)
    with np.load(path,allow_pickle=False) as z:
        for k,v in export.items():
            np.testing.assert_array_equal(v,z[k])
    for arm in ('A','Z','H'):
        result[arm]={k:float(np.mean([rows[d,arm][k][0] for d in SEEDS])) for k in metrics}
    for left,right in [('A','Z'),('Z','H'),('A','H')]:
        contrasts={}
        for k in metrics:
            delta=np.stack([rows[d,left][k]-rows[d,right][k] for d in SEEDS])
            m=delta.mean(axis=0)
            contrasts[k]={'delta':float(m[0]),'ci':np.quantile(m[1:],[.025,.975]).tolist(),
                          'per_seed':delta[:,0].tolist()}
        result['effects'][left+'-'+right]=contrasts
    write(STUDY/'ablation'/'report.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('mode',choices=['freeze','test','ablation'])
    {'freeze':freeze,'test':score_frozen,'ablation':ablation}[args.parse_args().mode]()
