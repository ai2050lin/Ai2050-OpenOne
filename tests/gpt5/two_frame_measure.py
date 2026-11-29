"""Evaluate locked prompts by complete response, without inspecting reference during decoding."""
from collections import Counter
import numpy as np
from scipy.stats import beta
from two_frame_history import D,BASE,ALT,WHY,TITLE,read,save,file_sha
from unaided_colour_memory import MODEL,COLORS,lines,write_lines
from unaided_bilingual_score import extract

CAT=('两问均同典型色','两问稳定同一异色','两问报色不同','回答未定')
def source(folder,wanted):
    native=read(folder/'native.json')
    assert native['exact']
    raw={a['case_id']:a for a in lines(folder/'native-answers.jsonl') if a['case_id'] in wanted}
    assert set(raw)==wanted
    fields={}
    for name,h in native['files'].items():
        assert file_sha(folder/name)==h
        with np.load(folder/name) as z:
            for j,id in enumerate(z['ids'].tolist()):
                if id in wanted:
                    fields[id]=dict(file=name,row=j,arrays={k:z[k][j].copy() for k in ('after20','after39')})
    assert set(fields)==wanted
    return raw,fields,native

def categorize(a,b,r):
    if not a or not b:return CAT[3]
    if a!=b:return CAT[2]
    return CAT[0] if a==r else CAT[1]

def statistics(ms):
    c=Counter(m['category'] for m in ms);n=len(ms);x=c[CAT[1]]
    return dict(n=n,counts={k:c[k] for k in CAT},proportion=x/n if n else None,
        interval=([0. if not x else float(beta.ppf(.025,x,n-x+1)),1. if x==n else float(beta.ppf(.975,x+1,n-x))] if n else None),
        finite_bounds=([x/n,(x+c[CAT[3]])/n] if n else None),discordance_gate=x>=18)

def evaluate():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    seal=read(D/'material-seal.json');plan=read(D/'protocol.json')
    assert file_sha(D/'material-seal.json')==plan['analysis']['selection']['seal']
    for n,h in seal['sha'].items():assert file_sha(D/n)==h
    for p in (BASE,*ALT):
        hist=read(D/'history.json')['parents'][p.name]
        for n in ('native-answers.jsonl','native.json','questions.jsonl'):assert file_sha(p/n)==hist['files'][n]
        assert read(p/'protocol.json')['acquisition']['model_snapshot']==plan['acquisition']['model_snapshot']
    qq=lines(D/'panel.jsonl');items=lines(D/'items.jsonl')
    old,old_fields,on=source(BASE,{q['parent_id'] for q in qq if q['parent_id']})
    new,new_fields,nn=source(D,{q['case_id'] for q in lines(D/'questions.jsonl')})
    assert on['weights']==nn['weights'] and on['eos']==nn['eos']
    sent={}
    for q in qq:
        k=q['case_id'];v=q['parent_id']
        if k not in seal['anchors']:continue
        sent[k]={t:old[v][t]==new[k][t] for t in ('generated_ids','scores','eos','output')}
        for f in ('after20','after39'):sent[k][f]=np.array_equal(old_fields[v]['arrays'][f],new_fields[k]['arrays'][f])
    good=all(all(x.values()) for x in sent.values()) and len(sent)==2
    save(D/'calibration.json',dict(checks=sent,passed=good))
    alt={}
    needed={tuple(pair) for item in items for pair in item['alt'] if pair}
    for p in ALT:
        for a in lines(p/'native-answers.jsonl'):
            key=(p.name,a['case_id'])
            if key in needed:alt[key]=(a,read(p/'native.json')['eos'])
    assert set(alt)==needed
    def decoded(a,eos_ids):
        seq=a['generated_ids'];eos=seq[-1] in eos_ids
        s=tok.decode(seq[:-1] if eos else seq,skip_special_tokens=False);h,lang,reason=extract(s,eos)
        assert s==a['output'] and eos==a['eos'] and a['first_id']==seq[0]
        return dict(text=s,ids=seq,pieces=[tok.decode([v]) for v in seq],eos=eos,
                    hue=h if lang=='English' else None,reason=reason if lang in (None,'English') else '非英语回答',
                    first_id=a['first_id'],scores=a['scores'])
    results=[];all_fields=[]
    for q in qq:
        k,v=q['case_id'],q['parent_id'];a,field=(old[v],old_fields[v]) if v else (new[k],new_fields[k])
        assert np.array(a['scores']).shape==(11,)
        vals=field['arrays'];j=len(all_fields)
        all_fields.append(np.stack((vals['after20'][1],vals['after39'][3])))
        results.append(dict(q,**decoded(a,on['eos']),source='历史同题' if v else '本轮实测',
             source_run=read((BASE if v else D)/'registration.json')['id'],source_field=field['file'],source_row=field['row'],row=j))
    write_lines(D/'case_results.jsonl',results)
    np.savez_compressed(D/'position-fields.npz',ids=[r['case_id'] for r in results],bf16=np.stack(all_fields))
    by={(r['noun'],r['frame']):r for r in results}
    for m in items:
        rr=[by[m['noun'],f] for f in (0,1)]
        m['answers']=[r['case_id'] for r in rr]
        m['category']=categorize(rr[0]['hue'],rr[1]['hue'],m['R'])
        m['alternate']=[decoded(*alt[tuple(p)]) if p else None for p in m['alt']]
        aa=m['alternate']
        m['alternate_category']=categorize(aa[0]['hue'],aa[1]['hue'],m['R']) if all(aa) else None
    write_lines(D/'pairs.jsonl',items)
    primary=[m for m in items if m['primary']]
    groups={'全家族代表':primary,'全部物名':items}
    for field in ('exposure','split'):
        groups.update({k:[m for m in primary if m[field]==k] for k in sorted({m[field] for m in primary})})
    alt_pr=[m for m in primary if m['alternate_category']]
    con=dict(run=read(D/'registration.json')['id'],calibrated=good,source=seal,
        paired={k:statistics(g) for k,g in groups.items()} if good else None,
        alternate=statistics([dict(m,category=m['alternate_category']) for m in alt_pr]),
        all_four_other=sum(m['category']==m['alternate_category']==CAT[1] and by[m['noun'],0]['hue']==m['alternate'][0]['hue'] for m in alt_pr),
        outcome_counts={str(f):{'total':len(items),'eos':sum(r['eos'] for r in results if r['frame']==f),'clear':sum(r['hue'] is not None for r in results if r['frame']==f)} for f in (0,1)},
        missing='无本轮因果干预；八步截断不算肯定答色；没有逐生成步头和MLP全场。')
    if not good:con['separate']={k:statistics([m for m in primary if m['prior_frame']==k]) for k in (False,True)}
    save(D/'conclusion.json',con);print('Calibration',good,'primary',statistics(primary) if good else con['separate'],flush=True)
