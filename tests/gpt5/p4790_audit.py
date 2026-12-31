"""Independent replay of intervention norms, signed label scores, upstream projections and greedy records."""
from p4790_cross import *
from p4789_judge import grade
from p4788_audit import read_down
import csv
rows=read(R/'panel.json');doc=read(R/'glm.json')
tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
def save(file,data):
    with file.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def data(r):return [json.loads(l)for l in (r/'case_results.jsonl').read_text('utf8').splitlines()]
def audit(r):
    p=r/'glm'
    assert sha(r/'seal.json')==read(p/'plan.json')['seal']
    for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    out=read(p/'outputs.json');expected=(screen if r==R else crossdesign)(rows)
    assert len(out)==len(expected)
    tr=np.load(p/'trace.npz');keep=list(tr['keep'])
    u=[keep.index(i)for i in doc['shared']];c=[keep.index(i)for i in doc['ctrl']]
    z=tr['z0'].astype(float);g=z[0][:,u];v=z[1][:,u];a=z[2][:,u]
    assert len(g)==len(doc['seq'])
    w=read_down('glm',list(map(int,keep)))
    own=a@w[:,u].T;active=z[2][:,c]@w[:,c].T
    gu=tr['rawGU'].astype(float)
    assert np.allclose(gu[:,:9]/(1+np.exp(-gu[:,:9])),g,atol=.0001)
    assert np.allclose(gu[:,9:],v,atol=.0001)
    errors=[];scores=tr['scores'];loc={int(k):j for j,k in enumerate(tr['competitors'])}
    for j in range(read(p/'audit.json')['steps']):
        z=tr['z'+str(j)].astype(float);errors.append(float(abs(z[0]*z[1]-z[2]).max()))
        activeids,idx=tr['index'+str(j)]
        assert list(activeids)==[k for k,x in enumerate(out)if len(x['tokens'])>j or j==1]
        if j==0:assert list(idx)==[x['seq']for x in out]
        else:
            keys=[(out[k]['seq'],*out[k]['tokens'][:j])for k in activeids]
            assert len(set(zip(keys,idx)))==len(set(keys))==len(set(idx))==z.shape[1]
    labels=list(doc['labels']);L=tr['labels0']
    nat={x['seq']:x for x in out if x['arm']=='raw'}
    vals=[];errs=[];tops=[];same=[]
    ns=tr['own'];sc=tr['scale'];de=tr['delta']
    for j,(x,y) in enumerate(zip(out,expected)):
        for k in 'seq row form source arm'.split():assert x[k]==y[k]
        seq=x['seq'];q=x['source'];arm=x['arm'];t=rows[x['row']];f=x['form']
        assert tk.encode(t['prompts'][f]).ids==doc['seq'][seq]
        assert x['text']==tk.decode(x['tokens'],skip_special_tokens=True)
        assert 1<=len(x['tokens'])==len(x['logit'])==len(x['rival'])==len(x['lp'])<=18
        assert x['stop']in ('limit','boundary','EOS') and max(x['lp'])<.001
        assert all(l>=b[1] for l,b in zip(x['logit'],x['rival']))
        for k,l in [(x['tokens'][0],x['logit'][0]),x['rival'][0]]:tops.append(abs(float(scores[j,loc[k]])-l))
        ref=nat[seq]
        if arm=='restore':
            assert x['tokens']==ref['tokens']
            same.append(abs(x['logit'][0]-ref['logit'][0]))
        m=own[seq];n=np.linalg.norm(m)
        h=active[seq] if arm=='active' else m if q is None else own[q]
        if arm in ('gate','up'):h=(g[q]*v[seq] if arm=='gate' else g[seq]*v[q])@w[:,u].T
        scale=n/np.linalg.norm(h)
        dx={'raw':m*0,'off':-m,'legacy':-m,'active':-scale*h}.get(arm,scale*h-m)
        errs.append(max(abs(scale-sc[j])/(1+scale),abs(n-ns[j])/(1+n),abs(np.linalg.norm(dx)-de[j])/(1+n)))
        clause,tag=grade(dict(value='flower',counter=''),x)
        fl,pl=[float(L[j,labels.index(k)])for k in ('flower','plant')]
        vals.append(dict(case=j,row=t['id'],form=f,seq=seq,prompt=t['prompts'][f],name=t['name'],group=t['group'],position=len(doc['seq'][seq])-1,
            arm=arm,source=q,donor=rows[q//2]['name'] if q!=None else '',top=x['lead'].strip(),second=tk.decode([x['rival'][0][0]]).strip(),
            topScore=x['logit'][0],secondScore=x['rival'][0][1],lead=x['logit'][0]-x['rival'][0][1],flower=fl,plant=pl,gap=fl-pl,
            answer=x['text'],stop=x['stop'],firstClause=clause,flowerTag=tag,sameText=x['tokens']==ref['tokens'],size=float(ns[j]),scale=float(sc[j]),delta=float(de[j])))
    stat=dict(run=sha(p/'done.json'),n=len(out),projection=float(abs(tr['components'].astype(float).sum(1)/tr['rms']-gu).max()),product=max(errors),direct=float(tr['directError']),top=max(tops),norm=max(errs),restore=max(same),replays=len(same),stop=dict(collections.Counter(x['stop']for x in out)))
    assert max(stat[k] for k in ['projection','direct','top','restore'])<.01 and max(errors)<.03 and max(errs)<1e-4,stat
    save(r/'cases.csv',vals)
    with (r/'case_results.jsonl').open('w',encoding='utf8')as f:
        for x in vals:print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=f)
    write(r/'check.json',stat);print(stat)
if __name__=='__main__':audit(H if 'cross'in sys.argv else R)
