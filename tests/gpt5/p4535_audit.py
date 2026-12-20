"""Independent checks of competition, label bounds and selection. Same host only."""
import p4524_base
from p4535_bounds import *
from p4535_matched import *
from p4535_triples import *
def audit35():
    print(parent.now(),'prior and inventories',flush=True);q=prior35()
    roots=[U35,A35,G35,C35,T35,I35,Z35,B35,RACK35]
    stages={z.name:check35(z)for z in roots}
    for d in roots:
        p=read(d/'offline_plan.json')
        need(p['snapshot']==q['snapshot']and p['design']==q['design']and
             all(stages[k]==v for k,v in p['inputs'].items()),'dependencies')
    need(book(U35)['source']==paths35(),'data integrity')
    print(parent.now(),'reconstruct',flush=True)
    # Derive observed and predicted rival from sorted score indexes; compare same-color substitution both ways.
    m=panel28(M34);obs=panel28(E34)['obs'];z=panel28(F34)['pooled'][:,:,0]
    pair=m['pair'];gold=m['gold'];tags=[];prior=panel28(T35);out=readcsv16(T35,'pairs.csv')
    mix=readcsv16(I35,'pairs.csv')
    for name in ['primary','same']:
        ix=pair[m['scope_'+name]];i,j=ix.T;labels=gold[ix]
        def rank(V):
            sort=np.argsort(-V,axis=-1,kind='stable')
            r0=sort[...,0];y=labels[:,:,None,None]
            k=(r0==y);a=np.where(k,sort[...,1],r0)
            ordered=np.take_along_axis(V,sort,axis=-1)
            valid=(ordered[...,0]-ordered[...,1]>1e-7)&(~k|(ordered[...,1]-ordered[...,2]>1e-7))
            return np.where(valid,2*a+k,-1)
        Y=rank(obs[ix,:,:,:11]);P=rank(z[ix])
        need((Y>=0).all(),'no ambiguous outcomes')
        aligned=(Y==P).all((1,3));swapped=(Y==P[:,::-1]).all((1,3))
        gen=m['gen'][i]
        check=[]
        for h,v in enumerate(['taxon','alias']):
            line=next(x for x in out if x['scope']==name and x['method']=='pooled' and x['held']==v)
            acc=float(np.mean([aligned[gen==u,h].mean()for u in set(gen)]))
            need(int(aligned[:,h].sum())==int(line['hits'])and abs(acc-float(line['joint']))<1e-12,'winner & rival')
            if name=='same':
                stats=next(k for k in mix if k['scope']=='all' and k['held']==v and k['method']=='pooled')
                need(int(stats['both'])==int((aligned[:,h]&swapped[:,h]).sum())and int(stats['other'])==int((~aligned[:,h]&swapped[:,h]).sum()),'identity')
            else:
                other=labels[:,::-1,None];third=((Y[:,:,h]%2==0)&(Y[:,:,h]//2!=other)).sum()
                need(int(third)==book(T35)['third'][v]['third'],'third')
            check.append(dict(held=v,observed=int(aligned[:,h].sum()),unchanged=int((aligned[:,h]&swapped[:,h]).sum())))
        tags.append(dict(scope=name,count=check))
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    # Independent word check, split before earliest delimiter, preserve punctuation inside the quotes.
    dev=obs[m['dev']].reshape(-1,16);seq=read(G35/'local/tokens.json');codes=readcsv16(C35)
    need(len(seq)==len(codes)==3424 and np.array_equal(np.load(G35/'local/replay.npy')[:,:15],dev[:,:15]),'first-step score')
    for ts,item in zip(seq,codes):
        s=tok.decode(ts,skip_special_tokens=False)
        stop=min(s.find(delim)for delim in ['"','”',chr(10),chr(13),'<|']if delim in s)
        ans=s[:stop].strip().lower().replace('grey','gray')
        need(item['word']==ans and int(item['full'])==(inv.HUES.index(ans)if ans in inv.HUES else -1),'word')
    # Rebuild allowed first prefixes from token strings, including all tied winners.
    f=obs.reshape(-1,16);candidates=[[int(v)]for v in f[:,11]]
    ids,hs,pred=locked35()
    need(read(Z35/'local/items.json')==ids and np.array_equal(pred[:,:15],np.load(Z35/'local/replay.npy')),'tie replay')
    for (step,i),ts in zip(ids,read(Z35/'local/maxima.json')):
        if not step:candidates[i]=ts
    strings={k:tok.decode([k],skip_special_tokens=False).strip().lower() for v in candidates for k in v}
    need(all(s.isascii() and s.isalpha()for s in strings.values()),'literal')
    can=np.array([any(inv.HUES[gold[i//4]].startswith(strings[t]) or (gold[i//4]==3 and 'grey'.startswith(strings[t]))for t in ts)for i,ts in enumerate(candidates)])
    need(np.array_equal(can,panel28(B35)['any0']),'prefix match')
    good=can.reshape(-1,4).all(1)
    ceilings={name:int(good[pair[m['scope_'+name]]].all(1).sum())for name in ['primary','all','dev','same']}
    need(ceilings['primary']==ceilings['all']==0,'bound')
    # Verify the lead lists from symbols, aliases, token unions and reference assignments.
    ref={v['code']:v for v in readcsv16(A35)}
    for r in readcsv16(RACK35):
        members=[ref[r[k]]for k in 'ABC']
        need(len({r[k] for k in 'ABC'})==3 and all((x['family'],x['genus'])==(r['family'],r['genus'])for x in members),'identity')
        need([x['color']for x in members]==[r['matching'],r['matching'],r['contrast']]and r['matching']!=r['contrast'],'reference')
        aa=set();bb=set()
        for k,v in zip('ABC',members):
            aa.update(tok.encode(r[k+'Taxon'],add_special_tokens=False).ids)
            bb.update(tok.encode(r[k+'Alias'],add_special_tokens=False).ids)
            need(any(x[0]==r[k+'Alias']and (not r['scope'].startswith('new')or x[3])for x in json.loads(v['aliases'])),'name')
        need(not aa&bb,'overlap')
    info=dict(phase=4535,parent=H34,scope=MODE15,receipt=None,snapshot=q['snapshot']['model_snapshot'],stages=stages,
      code={p.name:file_sha(p)for p in sorted(HERE.glob('p4535_*.py'))},joint=tags,ceilings=ceilings,words=len(seq),ties=len(ids),
      limit='Same host. Confirmed measurement and within-file consistency. No new blinded family, model edit, or evidence registration.')
    path=R35/'audit.json';emit28(path,info);print(parent.now(),file_sha(path),tags,ceilings,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit35()
