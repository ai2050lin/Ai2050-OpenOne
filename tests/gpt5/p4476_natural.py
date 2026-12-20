"""P4476 two true names, double order, matched lengths. No selection by model answers."""
from p4476_inventory import (p,BASE,mat,need,read,save,check_write,file_sha,digest,HUES,src,execute,logger,
    parent,Tokenizer,validate_plan,HERE,lines,b,np,threadpool_limits,floats,Counter,groupings,itertools,make,re)
from p4464_score import word
import p4476_inventory as m,p4475_natural as old
ROOT=BASE/'natural';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='d06c3cc1f797f3d6b49bc1b5a7fdef32cb27a70546fb0991eb83c7d6e52fabc2'
RULE=('P4476 mechanism development ONLY. Strict corroboration insufficient. Reference support is a stratum, not truth. '
 'Preselect max 128 different-flower, 48 same-flower and 40 same species different organ dyads one per genus globally. '
 'Both scientific and common prompts paired equal length in each order, prefer more support, disjoint token sets, '
 'then deterministic hash. Reserve doubly corroborated organ genera for organ. No selection by model, no prior subject intersections in declared scope. '
 'Deterministic hash 4/2/2 dyads pilot, remainder main. Same NP/PN format and >=65% both orders pooled, >=55% each for valid '
 'first, strict first and closed same as P4475. Report all, within-dyad correct vs reversed for both aliases, '
 'coverage over same and different. >=20 different genera each order and >=8 same and >=12 organ in BOTH names '
 'for external-success analysis, additionally require corroboration for both objects and parts. Never promote single '
 'source. Unconditional contrast of native model responses regardless of labels allowed if format passes. '
 'GPU 12GiB host9 GiB disk 8GiB time 2700s; 41 endpoints and hs28 prefix, A/B heads, C/D products and neighbors, B34.')
def choose():
    allr=read(m.D/'pool.json');pool=groupings([v for v in allr if v['new']])
    gused=set();out=[]
    def best(x,y,organ):
        z=[x['support'],len(y['fruit_sources']) if organ else y['support']]
        return (-min(z),x['shared']+y['shared']>0,-sum(z),digest([4476,x['taxon'],y['taxon']]))
    for tag,count,pilot in [('diff',128,4),('same',48,2),('organ',40,2)]:
        lst=[]
        for g,rr in pool.items():
            if g in gused:continue
            if tag!='organ' and any(v['fruit'] and v['fruit']!=v['flower'] and min(v['support'],len(v['fruit_sources']))>=2 for v in rr):continue
            opts=[]
            if tag=='organ':opts=[(x,x) for x in rr if x['fruit'] and x['fruit']!=x['flower']]
            else:
                for x,y in itertools.combinations(rr,2):
                    if x['lengths']!=y['lengths'] or x['family']!=y['family']:continue
                    if (x['flower']==y['flower'])!=(tag=='same'):continue
                    opts.append((x,y))
            if opts:
                x,y=min(opts,key=lambda v:best(*v,tag=='organ'))
                lst.append((best(x,y,tag=='organ'),g,x,y))
        # reserve a deterministic pilot from the selected genera independent of source score
        selected=sorted(sorted(lst)[:count],key=lambda v:digest([4476,tag,v[1]]))
        for j,(_,g,x,y) in enumerate(selected):
            gused.add(g)
            if tag!='organ' and int(digest([4476,g])[0],16)%2:x,y=y,x
            out.append((tag,'pilot' if j<pilot else 'main',x,y))
    return out
def build():
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    data=[];intro,nlab,plab=p.oldn.g.r.TASKS[0]
    pairs=choose()
    for i,(tag,stage,x,y) in enumerate(pairs):
        multi=min(x['support'],len(y['fruit_sources']) if tag=='organ' else y['support'])>=2
        for name in ('taxon','common'):
            for order in ('NP','PN'):
                two=[]
                for j,v in enumerate([x,y]):
                    part='fruit' if j and tag=='organ' else 'flower'
                    s=intro+'\n';off={}
                    for k in order:
                        label,value=(nlab,v[name]) if k=='N' else (plab,part)
                        s+=label+':\n';off[k]=(len(s),len(s)+len(value));s+=value+'\n'
                    s+='The answer is "'
                    e=tok.encode(s,add_special_tokens=False)
                    sp={k:[z for z,(lo,hi) in enumerate(e.offsets) if lo<c and hi>a] for k,(a,c) in off.items()}
                    need(tok.decode(e.ids)==s and len(e.ids)<=59 and set(re.findall('[a-z]+',s.lower())).isdisjoint(HUES),'prompt')
                    need(all(tok.decode([e.ids[z] for z in sp[k]])==s[a:c] for k,(a,c) in off.items()),'spans')
                    pos=[sp['N'][-1],sp['P'][-1],max(sp['N']+sp['P'])+1,len(e.ids)-1]
                    r=dict(case_id=f'S{i}:{name}:{order}:{j}',pair=i,stage=stage,panel=tag,side=j,name=name,order=order,
                        genus=v['genus'],family=v['family'],taxon=v['taxon'],noun=v[name],code=v['code'],field=part,
                        roots=[z['taxon'].split()[1][:5] for z in (x,y)],multiple=multi,shared=x['shared']+y['shared']>0,
                        sources=v[part+'_sources'],gold=HUES.index(v[part]),ids=e.ids,spans=sp,pos=pos,text=s,form=0)
                    two.append(r)
                a,d=two
                diff=[z for z,(v,u) in enumerate(zip(a['ids'],d['ids'],strict=True)) if v!=u]
                need(a['pos']==d['pos'] and a['spans']==d['spans'] and diff and
                        set(diff)<=set(a['spans']['P' if tag=='organ' else 'N']),'alignment')
                data.extend([dict(v,changed=diff) for v in two])
    need(len({v['text'] for v in data})==len(data)==8*len(pairs),'unique')
    return dict(**mat.ident(),cases=sorted(data,key=lambda v:v['stage']!='pilot'))
def design():
    q=build()
    return make(__file__,'natural','P4476 未问同属双名称及花果的双序自然颜色基线',
      '模型对同属颜色差异的反应能跨越名称和字段顺序。','逐属一对，两名称分别等长，按来源强度单列。',RULE,
      q,dict(seed=4440,parent=REF),[],True,list(range(41)),'NP/PN all native endpoints, late terminal units and hs28 prefix',5)
def prior():
    need(file_sha(m.D/'index.json')==REF and read(m.D/'conclusion.json')['development'],'material');b.prior(m)
def run(q,s):
    old.D=D;old.ROOT=ROOT;old.PF=PF
    try:old.run(q,s)
    finally:old.ROOT=p.BASE/'natural';old.D=old.ROOT/'local';old.PF=old.ROOT/'preflight.json'
def score(q,s,first):
    need(q==read(D/'questions.json'),'frozen');tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    report={};tab=[];stats=[]
    for stage in ('pilot','main'):
        rows=[v for v in q['cases'] if v['stage']==stage]
        x=np.load(D/f'{stage}_base.npz')['scores'];pred=b.color(x,q)
        gate=p.oldn.gate(x,q)
        need(gate==read(D/f'{stage}_gate.json'),'format')
        report[stage]=gate
        seq=read(D/f'{stage}_words.json')['tokens']
        need(np.array_equal(np.load(D/f'{stage}_prefix.npy',mmap_mode='r')[:,-1],
              np.load(D/f'{stage}_hs28.npy',mmap_mode='r')[:,3]),'hs28')
        tmp=[]
        for j,(r,t,y) in enumerate(zip(rows,seq,pred,strict=True)):
            text,closed,w=word(t,tok)
            need(t[0]==int(x[j,11]),'first')
            tmp.append(dict(case_id=r['case_id'],stage=stage,index=j,name=r['noun'],type=r['name'],field=r['field'],
                genus=r['genus'],panel=r['panel'],order=r['order'],multiple=r['multiple'],pair=r['pair'],
                gold=r['gold'],first=int(y),word=w,actual=text,strict=bool(y==w==r['gold'] and closed)))
        tab+=tmp
        for group in ['diff','same','organ']:
            for tier in ['all','multi','single']:
                use=[v for v in tmp if v['panel']==group and (tier=='all' or (tier=='multi')==v['multiple'])]
                if not use:continue
                shape=(-1,2,2,2)
                yes=np.array([v['strict'] for v in use]).reshape(shape)
                pair=yes.all(3)
                chosen=np.array([v['first'] if v['word']==v['first'] else -1 for v in use]).reshape(shape)
                y=np.array([v['gold'] for v in use]).reshape(shape)
                both=pair.all(1)
                res=dict(stage=stage,group=group,tier=tier,genera=len(pair),n=len(use),correct=int(yes.sum()),
                    science=int(yes[:,0].sum()),common=int(yes[:,1].sum()),science_pair=int(pair[:,0].sum()),
                    common_pair=int(pair[:,1].sum()),np=int(both[:,0].sum()),pn=int(both[:,1].sum()),
                    all8=int(both.all(1).sum()),alias_equal=int(((chosen[:,0]==chosen[:,1])&(chosen[:,0]>=0)).sum()),
                    reversed=int((chosen==y[:,:,:,::-1]).all(3).sum()) if group!='same' else None)
                stats.append(res);report[stage+group+tier]=res
    report['grade']=all(report.get('main'+g+'multi',{}).get(t,0)>=lim for g,lim in [('diff',20),('same',8),('organ',12)] for t in ['np','pn'])
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,8)
