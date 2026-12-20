"""P4473 local readback. Check the frozen inventories, name-only keys, assignments and raw answers."""
import csv,json,re
from tokenizers import Tokenizer
import p4473_panel as p,p4473_material as m,p4473_keys as k,p4473_alias as a
import p4473_knock as g,p4473_words as w,p4473_late as l
from p4473_keys import (np,lines,BASE,LS,DIM,need,HERE,digest,file_sha,read,save,check_write,src,parent,threadpool_limits)
def stage(mod):
    tag=mod.ROOT.name;pf=read(mod.PF)
    plan=read(mod.ROOT/'plan.json')
    need(digest(mod.design()[0])==digest(plan)==pf['plan_sha256'],'plan '+tag)
    need(not any(set(x['reasons'])&{'same_analysis_key','same_acquisition_key'} for x in pf['matches']),'duplicate')
    out=dict(receipt=file_sha(mod.PF),preflight=pf['preflight_id'],plan=pf['plan_sha256'],matches=len(pf['matches']),
        historical=len(pf['historical_matches']),bytes=sum(x.stat().st_size for x in mod.ROOT.rglob('*') if x.is_file()))
    if mod==p:
        need(not p.D.exists() and read(m.D/'stop.json')['state']=='stopped_before_analysis','panel')
        out.update(state='stopped_before_analysis')
    else:
        ix=read(mod.D/'index.json')
        need(ix['state']=='completed' and ix['run_id'] is None and ix['files']==src.inventory(mod.D),'index '+tag)
        out.update(state='completed',index=file_sha(mod.D/'index.json'),start=ix['start'],end=ix['end'])
    print(parent.now(),tag,out['state'],flush=True)
    return out
def bits(x):
    return (np.asarray(x).view('uint16').astype('uint32')<<16).view('float32')
def selectors(rows,owner,other):
    zone=np.load(k.D/'region.npy')
    ti,pos=np.where(zone>=2)
    selected=zone[ti,pos]==2
    expected=[(i,j+64-len(v['ids'])) for i,v in enumerate(rows) for j in v['spans']['N']]
    need(list(zip(ti[selected],pos[selected]))==expected,'name tokens')
    cuts=np.r_[0,np.cumsum((zone==2).sum(1))]
    proof=0;energy=np.zeros(len(rows))
    for block in LS:
        z=np.load(k.D/f'{block}_z.npy',mmap_mode='r')
        picks=np.load(k.D/f'keys{block}.npz')
        cal=np.load(k.D/f'cal{block}.npz')
        mu,scale,col=cal['mu'],cal['scale'],cal['w']
        index=np.flatnonzero(selected)
        for i in range(len(rows)):
            vals=bits(z[index[cuts[i]:cuts[i+1]]]).astype(float)
            centered=np.abs(vals-mu).max(0)*col
            for label,x in [('A',np.abs(vals).max(0)*col),('D',centered),('S',centered/scale)]:
                ids=picks[label][i]
                need(len(set(ids))==512 and (np.diff(x[ids])<=0).all(),'key order')
                cut=x[ids[-1]]
                x[ids]=-np.inf
                need(x.max()<=cut,'support')
                proof+=1
        masks=g.ids(rows,block)
        need(np.array_equal(masks[1],picks['S'][owner,:64]) and
              np.array_equal(masks[2],picks['S'][other,:64]),'whole prompt')
        e=np.load(k.D/f'{block}_energy.npy',mmap_mode='r')
        for i,ids in enumerate(masks[2]):energy[i]+=(e[i,ids]*col[ids]**2).sum()
        print(parent.now(),'B'+str(block),'keys replayed',flush=True)
    return proof,energy
def decisions(data,q):
    lookup={int(v):i for i,vv in enumerate(q['design']['choices']) for v in vv}
    return np.array([[lookup.get(int(x[11]),-1) if x[13]>x[14] else -1 for x in row] for row in data])
def scorecheck(mod,q):
    rows=q['cases'];raw=np.load(mod.D/'scores.npy')
    y=np.array([x['gold'] for x in rows])
    pred=decisions(raw,q)
    need(np.array_equal(pred[:,0],y),'baseline')
    margins=np.empty(pred.shape)
    for i,(v,row) in enumerate(zip(lines(mod.D),rows,strict=True)):
        need(v['case_id']==row['case_id'] and v['first']==pred[i].tolist(),'predictions')
        margins[i]=raw[i,:,y[i]].astype(float)-np.delete(raw[i,:,:11],y[i],axis=1).max(1)
        need(margins[i].tolist()==v['margin'],'margin')
    return pred,margins
def checkwords(rows,pred):
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    seq=read(w.D/'words.json')
    idx=[g.ARMS.index(key) for key in w.NAMES]
    y=np.array([v['gold'] for v in rows]);out=[]
    for i,(x,v) in enumerate(zip(rows,lines(w.D),strict=True)):
        need(v['case_id']==x['case_id'] and v['first']==pred[i,idx].tolist(),'word case')
        arr=[]
        for j,ids in enumerate(seq[i]):
            text=tok.decode(ids,skip_special_tokens=False)
            need(text==v['text'][j],'decode')
            match=re.search(r'["”\r\n]|<\|',text)
            label=text[:match.start()].strip().lower() if match else ''
            if label=='grey':label='gray'
            value=k.HUES.index(label) if label in k.HUES else -1
            arr.append(value if value==pred[i,idx[j]] else -1)
        need(arr==v['actual'],'complete')
        out.append(arr)
    return np.array(out)
def checkpairs(rows,owner):
    sel=read(a.D/'pairs.json')
    pairs=sel['pairs'];keys=sorted(map(int,sel['choices']))
    need(len(set(x for pair in pairs for x in pair))==2*len(pairs)==80,'disjoint')
    for i,j in pairs:
        block=[rows[u] for u in (owner[i],i,owner[j],j)]
        need(len(set(v['gold'] for v in block))==len(set(v['order'] for v in block))==
            len(set(v['form'] for v in block))==1,'matched')
        for x in block[::2]:
            for z in block[1::2]:need(p.toks(x).isdisjoint(p.toks(z)),'leak')
    report=read(a.D/'conclusion.json')
    with np.load(a.D/'similarity.npz') as f:
        for label in f.files:
            v=f[label];hit=0
            for u,t in pairs:
                i,j=keys.index(u),keys.index(t)
                hit+=int(v[i,i]+v[j,j]-v[i,j]-v[j,i]>0)
            need(hit==report[label]['success'],'scores')
    return len(pairs)
@threadpool_limits.wrap(limits=3)
def verify():
    check_write(BASE,2**20)
    stages={mod.ROOT.name:stage(mod) for mod in [p,m,k,a,g,w,l]}
    need(stages['material']['index']==k.REF and stages['keys']['index']==a.REF==g.REF and
         stages['knock']['index']==l.KNOCK==w.REF and stages['alias']['index']==l.REF,'chain')
    hist=read(m.D/'history.json')
    need(hist['old']==m.check_history()['old'],'catalogue')
    q=k.data();rows=q['cases'];y=np.array([x['gold'] for x in rows])
    anchors=np.array([i for i,x in enumerate(rows) if x['role']=='anchor'])
    owner=anchors[[x['refid'] for x in rows]];other=anchors[np.array([x['refid'] for x in rows])^1]
    need(len(anchors)==326 and len(set(x['taxon'] for x in rows))==326,'names')
    for i,x in enumerate(rows):
        need(rows[owner[i]]['taxon']==x['taxon']!=rows[other[i]]['taxon'] and y[owner[i]]==y[other[i]],'match')
        if x['subset']!='fitFamily':need(x['family'] not in q['trainfamilies'],'partition')
    count,energy=selectors(rows,owner,other)
    aliases=checkpairs(rows,owner)
    pred,margin=scorecheck(g,q);actual=checkwords(rows,pred)
    masks=k.groups(rows);valid=np.flatnonzero(masks['anchor'])
    fo=read(k.D/'forecasts.json');risk=read(g.D/'conclusion.json')['risk']
    need(stages['keys']['end']<stages['knock']['start'] and valid.tolist()==fo['eligible'],'time')
    raw=np.load(g.D/'scores.npy')[:,0]
    scores=np.sqrt(energy)/(1+(raw[:,13]-raw[:,14]))
    need(np.allclose(fo['predictions']['combined']['values'],scores,atol=1e-10,rtol=1e-10),'risk')
    for method,v in fo['predictions'].items():
        top=sorted(valid,key=lambda i:-v['values'][i])[:50]
        need(top==v['top'] and sum(pred[top,2]!=y[top])==risk['hits'][method],'prediction')
    for mod,x in [(g,pred),(w,actual)]:
        names=g.ARMS if mod==g else w.NAMES
        with (mod.D/'pairs.csv').open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                mask=masks[row['group']];i=names.index(row['arm'])
                need(sum(mask)==int(row['n']) and sum(x[mask,i]!=y[mask])==int(row['damage']),'recount')
                if mod==g:need(abs(float(row['loss'])-(margin[mask,0]-margin[mask,i]).mean())<1e-10,'effect')
    for key in ['S64','A64','S512']:
        i=w.NAMES.index(key);hit=actual[valid,i]!=y[valid];safe=actual[valid,i+1]==y[valid]
        need(sum(hit[::2]&safe[::2]&hit[1::2]&safe[1::2])==read(w.D/'conclusion.json')['both_'+key],'joint')
    _,data,s=l.design();ff,marg=scorecheck(l,data);late=read(l.D/'conclusion.json')
    for block in [*LS,34]:
        cols=np.load(l.D/f'columns{block}.npz')
        field=np.load(a.D/'late_keys.npy') if block==34 else np.load(k.D/f'keys{block}.npz')['S']
        for i,key in enumerate(('self','cross','peer','peerCross')):
            srcids=np.array(s['ids'])[np.arange(len(ff))^i]
            need(np.array_equal(cols[('L64' if block==34 else 'E64')+key],field[srcids,:64]),'four names')
    labels=np.array([x['gold'] for x in data['cases']])
    for j,label in enumerate(l.ARMS):
        need(int(sum(ff[:,j]!=labels))==late['all'][label]['damage'],'late rate')
        need(abs((marg[:,0]-marg[:,j]).mean()-late['all'][label]['margin_loss'])<1e-10,'late loss')
    report=dict(stages=stages,code=file_sha(HERE/'p4473_verify.py'),local_only=True,history=hist,
        decisions=int(pred.size),late=int(ff.size),words=int(actual.size),alias_pairs=aliases,keys_checked=count,
        risk=risk,bytes=sum(x['bytes'] for x in stages.values()))
    out=BASE/'verification.json'
    if not out.exists():save(out,report)
    need(report==read(out),'readback')
    print(parent.now(),report['bytes'],file_sha(out))
if __name__=='__main__':verify()
