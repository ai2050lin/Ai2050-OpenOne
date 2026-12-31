"""Audit supplementary GLM donor effects, keeping the recipient as grouping unit."""
from p4789_results import *
from p4789_hierarchy import H,subset,receivers,sources,design
def review():
    p=H/'glm';doc=read(H/'glm.json');d=read(p/'outputs.json');labels=list(doc['labels'])
    assert read(p/'plan.json')['seal']==sha(H/'seal.json')
    for root,key in [(ROOT,H/'seal.json'),(p,p/'done.json')]:
        for f,h in read(key).items():assert sha(root/f)==h
    ref=grid(records('glm'));tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    tr=np.load(p/'trace.npz');z=tr['z0'];keep=tr['keep'].tolist()
    w=read_down('glm',keep)
    def sub(ids):
        idx=[keep.index(i)for i in ids];return z[2][:,idx].astype(float)@w[:,idx].T
    own=sub(doc['shared']);active=sub(doc['ctrl']);delta=tr['delta']
    score=tr['labels0'].astype(float)
    gap=score[:,labels.index('flower')]-score[:,labels.index('plant')]
    ess=[];same=[];out=[];dose=[];agreements=[]
    assert len(d)==len(design(read(H/'panel.json')))==932
    with (p/'case_results.jsonl').open('w',encoding='utf8')as h:
        for j,(x0,x)in enumerate(zip(design(read(H/'panel.json')),d)):
            assert all(x[k]==x0[k]for k in ['seq','form','arm','row','source'])
            i=x['row'];f=x['form'];r=rows[i];a=x['arm'];src=x['source'];q=x['seq']
            assert x['text']==tok.decode(x['tokens'],skip_special_tokens=True)
            assert doc['seq'][q]==tok.encode(r['prompts'][f]).ids
            head=tok.decode(x['tokens'][:1]).strip();clause,status=grade(r,x)
            if a in ('raw','off','active'):
                b=ref[i,f][a];assert b['trace']['tokens'][0]==x['tokens'][0]
                ess.append(abs(x['logit'][0]-b['topLogit']))
                agreements.append(x['text']==b['answer'])
            v=own[q];val=active[q]if a=='active'else own[src if src is not None else q]
            size=np.linalg.norm(v);vec=val*(size/np.linalg.norm(val))
            shift=-vec if a=='active'else -v if a=='off'else vec-v
            dose.append(float(abs(delta[j]-np.linalg.norm(shift))/(1+size)))
            item=dict(row=i,form=f,name=r['name'],prompt=r['prompts'][f],arm=a,case=j,source=''if src is None else rows[subset[src//2]]['name'],
                lead=head,answer=x['text'],stop=x['stop'],status=status,flower=score[j,labels.index('flower')],plant=score[j,labels.index('plant')],
                gap=gap[j],size=size,change=float(delta[j]))
            print(json.dumps(dict(**item,trace=x),ensure_ascii=False),file=h);out.append(item)
    g=grid(out)
    assert max(ess)<.01 and max(dose)<.0001
    effects=[];ok=[]
    for i in receivers:
        for f in [0,1]:
            y=g[i,f];a=y['raw'];off=y['off']
            assert a['answer']==y['restore']['answer']
            eligible=a['lead']=='flower'and a['status']=='hit'and off['lead']=='plant'and off['status']=='higher'and y['active']['lead']=='flower'and y['active']['status']=='hit'
            res=dict(row=i,form=f,name=rows[i]['name'],eligible=eligible,raw=a['gap'],off=off['gap'],active=y['active']['gap'],self=y['self']['gap'])
            for term,items in sources.items():
                u=[y[term+str(k)]for k in items if k!=i]
                res[term+'N']=len(u);res[term+'Win']=sum(z['lead']=='flower' and z['status']=='hit'for z in u)
                res[term+'Mean']=float(np.mean([z['gap'] for z in u]))
                res[term+'Gain']=res[term+'Mean']-off['gap']
            res['passCase']=bool(eligible and res['flowerWin']>.5*res['flowerN']and
                all(res['flowerWin']/res['flowerN']>res[t+'Win']/res[t+'N']for t in ('plant','furniture')))
            effects.append(res)
            if eligible:
                ok.append(res);print(i,f,[(k,round(v['gap'],3),v['lead'],v['status'])for k,v in y.items()])
    save(p/'answers.csv',out);save(atlas/'glm_hierarchy.csv',effects)
    dist={}
    for term in sources:
        values=[np.mean([x[term+'Gain']for x in effects if x['row']==i])for i in receivers if i<32]
        dist[term]=dict(median=float(np.median(values)),positive=sum(int(v>0)for v in values))
    passed=all(any(x['row']==i and x['passCase']for x in ok)for i in [31,263]) and all(x['passCase']for x in ok)
    print('pass',passed,'other',dist,'replay',sum(agreements),len(agreements),max(ess),max(dose))
    write(H/'conclusion.json',dict(n=len(out),audit=dict(source=sha(p/'done.json'),maxLogit=max(ess),maxWrite=max(dose),n=len(agreements),equal=sum(agreements),stop=counts(y['stop']for y in out)),
                qualified=ok,passGate=passed,other=dist))
if __name__=='__main__':review()
