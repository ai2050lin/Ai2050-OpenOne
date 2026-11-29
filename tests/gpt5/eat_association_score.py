"""CPU-only discovery fit and archived Qwen prediction audit for admitted EAT cues."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, softmax

from eat_association_colour import D, TRANSFER, TRAIN, MIXTURE, old, read, save, file_sha, lines, verify
from full_request_shift_score import by_word, centered


def inputs():
    verify()
    cap=read(D/'capacity.json')
    assert cap['gate'],'EAT material gate did not pass; do not open model score artifacts.'
    lock=read(D/'material-lock.json')
    assert lock['sha']==file_sha(D/'local-counts.json') and lock['material']==file_sha(D/'capacity.json')
    qfit,qtest=old.question_maps()
    return lock,read(D/'local-counts.json'),qfit,qtest


def pool_probability(p,positions):
    a=np.array([p[ids].sum() for ids in positions.values()])
    assert np.isfinite(a).all() and (a>0).all()
    return a/a.sum()


def log_probability(p):
    return np.log(p)


def adjust(p,h,beta):
    return softmax(log_probability(p)+beta*h)


def human_direction(counts,g):
    local=(counts+8*g)/(counts.sum()+8)
    return np.log(local/g)


def fitted(base,true,hs):
    def d(beta):
        diffs=[np.dot(adjust(b,h,beta)-p,h) for b,p,h in zip(base,true,hs,strict=True)]
        return float(np.mean(diffs))
    left,right=d(0.),d(2.)
    factor=0. if left>=0 else 2. if right<=0 else brentq(d,0.,2.,xtol=1e-12)
    return dict(beta=factor,gradient=[left,d(factor),right])


def kl(p,q):
    return float(np.sum(p*(np.log(p)-np.log(q))))


def fit_human():
    lock,human,qfit,_=inputs()
    certain=[k for k,v in human.items() if v['fit'] and v['valid']]
    all_train=sorted({k for k,arm in qfit})
    assert len(all_train)==53 and len(certain)>=28
    actual=by_word(TRAIN)
    fit={k:{arm:centered(actual[qfit[k,arm]['case_id']]) for arm in ('color','word')} for k in all_train}
    nw=len(all_train)-1
    shifts=sum(v['color']-v['word'] for v in fit.values())
    train_word={k:softmax(v['word']) for k,v in fit.items()}
    train_color={k:softmax(v['color']) for k,v in fit.items()}
    cbig=sum(train_color.values());wbig=sum(train_word.values())
    lam=read(MIXTURE/'weight.json')['value']
    derived={}
    for k in certain:
        shift=(shifts-(fit[k]['color']-fit[k]['word']))/nw
        shared=(cbig-train_color[k])/nw
        word_shared=(wbig-train_word[k])/nw
        own=(1-lam)*shared+lam*softmax(fit[k]['word']+shift)
        # Direct sums can leave tiny negative values after subtracting a dominating term.
        assert (shared>0).all() and (word_shared>0).all()
        derived[k]=dict(prior=shared,own=own,color=train_color[k],word_prior=word_shared,word=train_word[k])
    result={}
    for group,positions in lock['token_ids'].items():
        vectors={k:np.array([human[k]['pools'][group][w] for w in positions],dtype=float) for k in certain}
        total=sum(vectors.values())
        g=(total+.5)/(total+.5).sum()
        directions=[]
        for k in certain:
            leave=total-vectors[k]+.5
            directions.append(human_direction(vectors[k],leave/leave.sum()))
        panel={b:[pool_probability(derived[k][b],positions) for k in certain]
               for b in ('prior','own','color','word_prior','word')}
        result[group]=dict(g=g.tolist(),prior=fitted(panel['prior'],panel['color'],directions),
            own=fitted(panel['own'],panel['color'],directions),
            word_prior=fitted(panel['word_prior'],panel['word'],directions),
            train_coverage=sum(v.sum()>0 for v in vectors.values()))
    save(D/'fit-result.json',dict(panels=result,fit_families=certain,source=lock['sha'],lambda_fixed=lam,
        word_prior_sha=hashlib.sha256((wbig/len(all_train)).tobytes()).hexdigest(),
        utc=datetime.now(timezone.utc).isoformat(),held_target_opened=False))
    print('Discovery-only parameters sealed:',len(certain),'families.',flush=True)


def evaluate():
    lock,human,qfit,qtest=inputs()
    params=read(D/'fit-result.json')
    assert params['held_target_opened'] is False and params['source']==lock['sha']
    assert set(params['fit_families']).issubset({k for k,arm in qfit})
    with np.load(TRANSFER/'fit.npz') as z:
        shared=np.exp(z['constant'])
    train_first=by_word(TRAIN)
    word_shared=sum(softmax(centered(train_first[q['case_id']])) for (k,arm),q in qfit.items() if arm=='word')/53
    assert len({k for k,arm in qfit})==53
    fit_path=MIXTURE/'forecast.npz'
    seal=read(MIXTURE/'forecast-seal.json')
    assert file_sha(fit_path)==seal['sha256']
    with np.load(fit_path) as z:
        ids=z['ids'].tolist()
        probs=z['probability']
    own={k:probs[i] for i,k in enumerate(ids)}
    assert all(hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()==seal['per_family'][k] for k,v in own.items())
    pairs=lock['confirmed_pairs']
    arms={a:by_word(TRANSFER/a) for a in ('word','color')}
    answers={a:{v['case_id']:v for v in lines(TRANSFER/a/'native-answers.jsonl')} for a in arms}
    reopened=[]
    by_panel=defaultdict(dict)
    for a,b in pairs:
        for k,peer in [(a,b),(b,a)]:
            toks={z:qtest[k,z]['case_id'] for z in ('color','word')}
            scores={z:softmax(centered(arms[z][toks[z]])) for z in arms}
            for arm in scores:
                assert int(np.argmax(scores[arm]))==answers[arm][toks[arm]]['first_id']
            reopened.append(dict(id=k,name=human[k]['noun'],peer=human[peer]['noun'],
                word_case=toks['word'],color_case=toks['color'],
                word_answer=answers['word'][toks['word']]['output'],
                color_answer=answers['color'][toks['color']]['output'],
                first_id=answers['color'][toks['color']]['first_id'],
                word_first_id=answers['word'][toks['word']]['first_id']))
            for g,positions in lock['token_ids'].items():
                p=params['panels'][g];g0=np.array(p['g'])
                cue=np.array([human[k]['pools'][g][w] for w in positions],dtype=float)
                donor=np.array([human[peer]['pools'][g][w] for w in positions],dtype=float)
                human_vector=human_direction(cue,g0);wrong=human_direction(donor,g0)
                c=pool_probability(shared,positions)
                model=pool_probability(own[k],positions)
                t=pool_probability(scores['color'],positions)
                word=pool_probability(scores['word'],positions)
                w0=pool_probability(word_shared,positions)
                forecasts=dict(prior=c,prior_h=adjust(c,human_vector,p['prior']['beta']),
                    own=model,own_h=adjust(model,human_vector,p['own']['beta']),
                    wrong=adjust(model,wrong,p['own']['beta']))
                m={k2:kl(t,v) for k2,v in forecasts.items()}
                m['word_shared']=kl(word,w0)
                m['word_h']=kl(word,adjust(w0,human_vector,p['word_prior']['beta']))
                by_panel[g][k]=dict(kl=m,answer_inside_panel=int(np.argmax(scores['color'])) in sum(positions.values(),[]),
                    observed_conditional_max=list(positions)[int(t.argmax())],
                    own_top=list(positions)[int(forecasts['own'].argmax())],
                    adjusted_top=list(positions)[int(forecasts['own_h'].argmax())],
                    gains=dict(shared=m['prior']-m['prior_h'],own=m['own']-m['own_h'],
                               wrong=m['wrong']-m['own_h'],open_word=m['word_shared']-m['word_h']))
    bootstrap=np.random.default_rng(3274).integers(0,len(pairs),(30000,len(pairs)))
    panel_summary={}
    for name,items in by_panel.items():
        estimates={}
        for contrast in ('shared','own','wrong','open_word'):
            paired=np.array([(items[a]['gains'][contrast]+items[b]['gains'][contrast])/2 for a,b in pairs])
            lower,upper=np.quantile(paired[bootstrap].mean(1),[.025/3,1-.025/3])
            estimates[contrast]=dict(mean=float(paired.mean()),interval=[float(lower),float(upper)],
                positive=int((paired>0).sum()),passed=bool(paired.mean()>=.05 and lower>0))
        panel_summary[name]=dict(contrasts=estimates,kl={mode:float(np.mean([v['kl'][mode] for v in items.values()]))
               for mode in next(iter(items.values()))['kl']})
    confirm=all(panel_summary['basic']['contrasts'][k]['passed'] for k in ('shared','own','wrong'))
    save(D/'forecast-evaluation.json',dict(panels=panel_summary,passed=confirm,pairs=len(pairs),items=len(reopened),
                new_forwards=0,held_logits_read=True,fit_seal=file_sha(D/'fit-result.json')))
    saves={g:d for g,d in by_panel.items()}
    save(D/'per-item-scores.json',dict(model_answers=reopened,panels=saves))
    with (D/'output.log').open('a',encoding='utf8') as log:
        print(datetime.now(timezone.utc).isoformat(),'Reused',len(reopened),'original answer pairs. Confirmatory result:',confirm,file=log,flush=True)
    print(panel_summary['basic'],'passed',confirm,flush=True)
