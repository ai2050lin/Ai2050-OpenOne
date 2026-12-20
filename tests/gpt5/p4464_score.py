"""Natural baselines. Full vocabulary first, closed word and joint species stability."""
from p4464_run import (np,D,need,read,src,ok,HUES,color,Tokenizer,parent,f64)
from p4464_cuda import finish
import re

def word(seq,tok):
    text=tok.decode(seq,skip_special_tokens=False)
    closed=finish(seq,tok)
    out=re.split('["”\\r\\n]|<\\|',text,1)[0].strip().lower()
    if out=='grey':out='gray'
    return text,closed,(HUES.index(out) if closed and out in HUES else -1)
def score(q):
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    need(q==read(D/'questions.json'),'questions')
    table=[];species=[];groups=[];report={}
    with np.load(D/'embeddings.npz') as f:byid=dict(zip(f['keys'],f['vectors']))
    for stage in ['pilot','main']:
        rows=[x for x in q['cases'] if x['stage']==stage]
        with np.load(D/(stage+'_base.npz')) as f:s=f['scores'];raw=f['raw']
        gate=ok(s,q)
        need(gate==read(D/(stage+'_gate.json')),'gate')
        start=np.load(D/(stage+'_hs00.npy'),mmap_mode='r')
        need(np.array_equal(np.stack([[byid[x['ids'][i]] for i in x['pos']] for x in rows]),start),'embedding lookup')
        logits=np.load(D/(stage+'_logits.npy'),mmap_mode='r')
        need(np.array_equal(f64(logits[:,sum(q['design']['choices'],[])]),raw),'logits')
        first=color(s,q)
        words=read(D/(stage+'_words.json'))['tokens']
        need([v[0] for v in words]==s[:,11].tolist(),'first')
        for j in range(1,5):
            indices=[i for i,v in enumerate(words) if len(v)>j]
            if indices:
                with np.load(D/f'{stage}_generation{j}.npz') as f:
                    need(indices==f['indices'].tolist() and [words[i][j] for i in indices]==f['scores'][:,11].tolist(),'continuation')
        gold=np.array([x['gold'] for x in rows])
        full=[]
        for x,seq,y,p in zip(rows,words,first,s,strict=True):
            text,closed,z=word(seq,tok)
            need((len(seq)==5 or closed) and not any(finish(seq[:j],tok) for j in range(1,len(seq))),'stop')
            full.append(z)
            item={k:x[k] for k in ['case_id','symbol','family','noun','name','field','order','form','stage','newgenus','hint']}
            table.append(dict(**item,ref=HUES[x['gold']],first=HUES[y] if y>=0 else 'other',actual=text,closed=closed,
                  word=HUES[z] if z>=0 else 'other',match=bool(x['gold']==z),first_match=bool(x['gold']==y),tie=bool(p[13]==p[14])))
        full=np.array(full)
        joint=(first==gold)&(full==gold)
        for tag in ['all','name','form','order','field','newgenus','hint']:
            for label in (['all'] if tag=='all' else sorted(set(x[tag] for x in rows))):
                i=np.array([tag=='all' or x[tag]==label for x in rows])
                groups.append(dict(stage=stage,by=tag,label=label,n=int(i.sum()),colour=int((first[i]>=0).sum()),
                    first=int((first[i]==gold[i]).sum()),closed_word=int((full[i]>=0).sum()),
                    match=int((full[i]==gold[i]).sum()),strict=int(joint[i].sum())))
        arr=joint.reshape(-1,2,4,2)
        truth=gold.reshape(-1,2,4,2)
        resp=full.reshape(-1,2,4,2)
        for j,sub in enumerate(arr):
            r=rows[j*16]
            species.append(dict(stage=stage,symbol=r['symbol'],family=r['family'],common=r['noun'],scientific=rows[j*16+8]['noun'],
                flower=HUES[r['gold']],fruitseed=HUES[rows[j*16+1]['gold']],correct=int(sub.sum()),
                flower_ok=bool(sub[:,:,0].all()),fruitseed_ok=bool(sub[:,:,1].all()),both=bool(sub.all()),
                common_ok=bool(sub[0].all()),scientific_ok=bool(sub[1].all())))
        diff=truth[:,0,0,0]!=truth[:,0,0,1]
        same=(resp[:,0]==resp[:,1])&(resp[:,0]>=0)
        stable=int(arr.all(axis=(1,2,3)).sum())
        report[stage]=dict(gate=gate,n=len(rows),species=len(arr),both=stable,correct=int(joint.sum()),
            flower=int(arr[:,:,:,0].all((1,2)).sum()),fruitseed=int(arr[:,:,:,1].all((1,2)).sum()),
            common=int(arr[:,0].all((1,2)).sum()),scientific=int(arr[:,1].all((1,2)).sum()),
            aliases_same=int(same.sum()),comparisons=same.size,closed=sum(finish(s,tok) for s in words),
            unequal_parts=int(diff.sum()),unequal_strict=int(arr[diff].all(axis=(1,2,3)).sum()))
    src.write_csv(D/'groups.csv',groups)
    report['pass']=bool(report['main']['gate']['passed'] and report['main']['both']>=20)
    return report,table,species
