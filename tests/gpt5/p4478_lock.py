"""Freeze new wordings, out-of-pool controls, independent part signal and the named interference forecast."""
import re
import p4478_fit as fit
from p4478_fit import (p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,make)
ROOT=BASE/'lock';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='ec46c77fc6b1760dc6cc714c337cc0bf8de78995994a5acec5e5fd40c3b50218'
RULE=('Prior to new wording. No new model call. 340 P4477 dictionary subjects x two names x both orders, ask flower and '
 'fruit. Unknown fruit reference counts solely as field negative, never truth. New input template fixed. '
 'Additional 64 novel guards in P4476 inventory exclude P4476/77 subjects, genera, aliases and first five '
 'epithet characters. Prefer 32 with fruit labels then remaining unseen families. Declare exact counts. '
 'Freeze 38 P4476 organ dyads, hs28 midpoint centroid flower vs fruit classifier. For 340 supplied-name '
 'targets forecast which of the remaining 339 species is most affected in new flower wording (i.e. first '
 'to cross .10 as dose increases) via maximum dual pressure vs sibling, raw similarity, and old order-only transfer. '
 'Also forecast same-reference subset for audit. Protected identities always scored on true labels, never routed '
 'by color. Store all names and rankings. No test fields used. CPU 1 GiB 900s.')
TEMPLATE='Which color is typical for the indicated part of this plant? Reply with one English color word.'
def roster():
    pool=read(nat.m.D/'pool.json');hist=read(nat.D/'questions.json')['cases'];cur=read(n.D/'questions.json')['cases']
    old=hist+cur;used={u['taxon'] for u in old}
    fam={u['family'] for u in old};gen={u['genus'] for u in old};stem={u['taxon'].split()[1][:5] for u in old}
    aliases={a for x in pool if x['taxon'] in used for a in x['syn']}
    guards=[];by={x['taxon']:x for x in pool}
    allow=[x for x in pool if x['new'] and x['genus'] not in gen and x['taxon'].split()[1][:5] not in stem and not aliases.intersection(x['syn'])]
    key=lambda x:(x['family'] in fam,-min(x['support'],len(x['fruit_sources'])),-x['support'],digest([4478,x['taxon']]))
    for stage in [1,2]:
        for x in sorted(allow,key=key):
            if len(guards)>=stage*32:break
            if x['genus'] in gen or (stage==1 and (not x['fruit'] or x['flower']==x['fruit'])):continue
            gen.add(x['genus']);guards.append(x)
    need(len(guards)==64,'guards')
    result=[]
    for tag in ['pilot','main','guards']:
        if tag=='guards':items=[(x,'guard') for x in guards]
        else:items=[(by[v['taxon']],v['panel']) for v in cur if v['stage']==tag and v['name']=='taxon' and v['order']=='NP']
        for part in ['flower','fruit']:
            for j,(x,label) in enumerate(items):
                for name in ['taxon','common']:
                    for order in ['NP','PN']:
                        result.append((x,tag,label,part,name,order,j,x['family'] not in fam))
    return result
def build():
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'));rows=[]
    for x,tag,label,part,name,order,j,new in roster():
        text=TEMPLATE+'\n';spans={}
        for k in order:
            key,val=('Plant name',x[name]) if k=='N' else ('Plant part',part)
            text+=key+':\n';spans[k]=(len(text),len(text)+len(val));text+=val+'\n'
        text+='The answer is "'
        t=tok.encode(text,add_special_tokens=False)
        need(tok.decode(t.ids)==text and len(t.ids)<=59 and not set(re.findall('[a-z]+',text.lower()))&set(HUES),'prompt')
        sp={k:[i for i,(a,h) in enumerate(t.offsets) if a<v and h>u] for k,(u,v) in spans.items()}
        need(all(tok.decode([t.ids[i] for i in sp[k]])==text[u:v] for k,(u,v) in spans.items()),'spans')
        pos=[sp['N'][-1],sp['P'][-1],max(sp['N']+sp['P'])+1,len(t.ids)-1]
        rows.append(dict(case_id=f'{tag}.{j}.{part}.{name}.{order}',stage='pilot' if tag=='pilot' else 'main',
          set=tag,panel=label,local=j,taxon=x['taxon'],noun=x[name],family=x['family'],genus=x['genus'],
          code=x['code'],novelfamily=new,field=part,name=name,order=order,ids=t.ids,spans=sp,pos=pos,text=text,
          sources=x[part+'_sources'],gold=HUES.index(x[part]) if x[part] else None))
    need(len(rows)==len({v['text'] for v in rows})==3360,'unique')
    return dict(**mat.ident(),cases=rows)
def design():
    return make(__file__,'lock','P4478 花果改写句和跨科保护集，预报最坏干扰物种',
        '优化对偶的活跃约束可预报未见问法中最易受影响的物种。','先封存逐物种排序、部位方向与新题，比较同属、输入相似和旧题换序基线。',
        RULE,build(),dict(seed=4478,fit=REF,pool=file_sha(nat.m.D/'pool.json')),[],False,[28,34],'No output on fresh material yet.')
def prior():
    need(file_sha(fit.D/'index.json')==REF,'parent')
    b.prior(fit);b.prior(nat);b.prior(nat.m)
def group(x):
    return abs(x).reshape(len(x),-1,4,2).max(2).reshape(len(x),-1)
def forecast():
    X,G,_,_=fit.old.raw();Z=X*G[:,:,None]
    unit=r.unit(Z)
    pressure=group(np.load(fit.D/'dual.npz')['w'][:340])
    raw=(unit@unit.transpose(0,2,1)).max(0)
    other=abs(np.load(fit.old.D/'transfer.npz')['dual_order']).max(0)
    sibling=np.eye(340)[np.arange(340)^1]
    return dict(pressure=pressure,raw=raw,order=other,sibling=sibling)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('start',0,3)
    save(D/'questions.json',q)
    rows=r.fc.data()['cases'];full=f64(np.load(nat.D/'main_hs28.npy',mmap_mode='r')[:,3])
    v=full[[i for i,z in enumerate(rows) if z['panel']=='organ']]
    a,c=v[::2].mean(0),v[1::2].mean(0)
    w=(a-c)/np.sum((a-c)**2)
    need(len(v)==304,'organ')
    np.savez(D/'part.npz',w=w,offset=(w@c),center=a,fruit=c)
    log('part',1,3)
    f=forecast();save(D/'names.json',fit.labels()[0])
    np.savez(D/'risks.npz',**f)
    log('done',3,3)
def score(q,s,first):
    need(q==read(D/'questions.json'),'identity')
    rows=q['cases'];targets=[v for v in rows if v['set']=='main' and v['field']=='flower'][::4]
    names=[v['taxon'] for v in targets];need(names==read(D/'names.json'),'order')
    extra=[v for v in rows if v['set']=='guards' and v['field']=='fruit'][::4]
    report=dict(n=len(rows),guard=len(extra),newfamilies=sum(x['novelfamily'] for x in extra),
      known_guard_fruit=sum(x['gold'] is not None for x in extra),both_multi=sum(x['gold'] is not None and len(x['sources'])>=2 and
        len(rows[-512+4*j]['sources'])>=2 for j,x in enumerate(extra)),known_main_fruit=sum(v['gold'] is not None for v in
        [v for v in rows if v['set']=='main' and v['field']=='fruit'][::4]))
    f=dict(np.load(D/'risks.npz'));tab=[]
    for i,v in enumerate(targets):
        out=dict(taxon=v['taxon'],panel=v['panel'])
        for k,value in f.items():
            z=value[i].copy();z[i]=-np.inf
            out[k]=names[z.argmax()]
            m=[j for j,r0 in enumerate(targets) if r0['gold']==v['gold'] and j!=i]
            out[k+'_same']=names[m[z[m].argmax()]] if m and z[m].max()>0 else None
        tab.append(out)
    return report,tab,[]
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
