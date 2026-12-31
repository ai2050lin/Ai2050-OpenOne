"""Cluster by name within each frame. Keep all free outputs, including failed and incomplete cases."""
from p4791_check import *
from scipy.stats import rankdata
def byitem(root):
    d=lines(root);return [{x['arm']:x for x in d[i:i+7]} for i in range(0,len(d),7)]
def pick(data,f):return [x for x in data if x['raw']['form']==f and x['raw']['split']=='test']
def ci(vals):
    a=np.array(vals);m=np.random.default_rng(4791).choice(a,(10000,len(a))).mean(1)
    return [float(a.mean()),*np.quantile(m,[.025,.975]).tolist()]
def auc(a,b):
    d=np.array(a)[:,None]-np.array(b)
    return float(((d>0)+.5*(d==0)).mean())if d.size else None
def complete(x):return x['stop']!='limit'
def changed(x,y):return x['first']!=y['first']
def recovered(x,y):return x['answer']==y['answer'] and complete(x) and complete(y)
def damage(x,y):return complete(x) and complete(y) and changed(x,y) and x['answer']!=y['answer']
def natural():
    d=byitem(R);summary=[];pairs=[];flips=[]
    for f in range(4):
        items=pick(d,f);base=[x['raw']for x in items]
        refs=[v for v in base if v['group']=='flower'];others=[v for v in base if v['group']!='flower']
        info=dict(f=f,n=len(items),nFlower=len(refs),complete=sum(map(complete,base)),literal=sum(x['coverage']=='literal' for x in base),tops=collections.Counter(x['top']for x in base).most_common(6))
        for m in ['gate','ctrlGate','up','z']:
            a=[x[m]for x in refs];b=[x[m]for x in others]
            info[m]=[auc(a,b),np.median(a),np.median(b),auc(np.abs(a),np.abs(b))]
        info['vsleaf']=auc([x['gate']for x in refs],[x['gate']for x in others if x['group']=='leaf'])
        # Compare literal first token across categories and restrict the stronger control to matching length and disjoint noun ids.
        doc=read(R/'glm.json')
        def span(x):
            i=x['item'];return [doc['seq'][i][k] for k in doc['spans'][i]]
        for strict in (0,1):
            ps=[]
            for a in refs:
                for b in others:
                    if not(complete(a) and complete(b)and a['first']==b['first']):continue
                    if strict and (a['position']!=b['position'] or len(span(a))!=len(span(b)) or set(span(a))&set(span(b))):continue
                    ps.append((abs(a['lead']-b['lead']),a['row'],b['row'],a,b))
            used=set();records=[]
            for delta,i,j,a,b in sorted(ps):
                if i in used or j in used:continue
                used.update([i,j]);records.append(dict(form=f,strict=strict,A=a['name'],B=b['name'],same=a['top'],diff=delta,gA=a['gate'],gB=b['gate'],gap=a['gate']-b['gate'],ctrl=a['ctrlGate']-b['ctrlGate']))
            pairs.extend(records);info['pair'+str(strict)]=[len(records),sum(v['gap']>0 for v in records),sum(v['ctrl']>0 for v in records)]
        for name in ['off','ctrl','nine','alone','plus','minus']:
            info[name]=[sum(changed(x['raw'],x[name]) for x in items),sum(damage(x['raw'],x[name])for x in items),sum(damage(x['raw'],x[name])and x['raw']['coverage']=='literal'and x[name]['coverage']=='unmatched' for x in items)]
        info['rescue']=sum(damage(x['raw'],x['nine']) and recovered(x['raw'],x['alone'])for x in items)
        info['pulse']=sum(changed(x['plus'],x['minus'])for x in items)
        info['inv']=sum((x['raw']['gap']-x['off']['gap'])*x['raw']['z']<=0 for x in items)
        summary.append(info)
    for x in d:
        if any(changed(x['raw'],x[k])for k in ('off','ctrl','nine','alone')):
            flips.append(dict(item=x['raw']['item'],split=x['raw']['split'],prompt=x['raw']['prompt'],z=x['raw']['z'],lead=x['raw']['lead'],**{k:v['answer']for k,v in x.items()}))
    save(R/'flips.csv',flips);save(R/'matched.csv',pairs)
    write(R/'natural.json',summary)
    for x in summary:print(x)
if __name__=='__main__':natural()
