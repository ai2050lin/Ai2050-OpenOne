"""Rebuild native cards for the P4762 release. Only discovery data define membership."""
from p4762_score import *
from collections import defaultdict,Counter
import hashlib
release=base/'p4762'
def structural(k,loc,tk):
    # Structural coupling for unit activation +1. These are NOT intermediate logits.
    import torch
    from safetensors import safe_open
    d=MODELS[k];idx=read(d/'model.safetensors.index.json')['weight_map']
    def weight(n):
        with safe_open(str(d/idx[n]),framework='pt',device='cpu') as f:return f.get_tensor(n)
    gamma=weight('model.norm.weight').float()
    cols=[]
    for j,m in loc.items():
        W=weight(f'model.layers.{j}.mlp.down_proj.weight')
        cols.append(W[:,m].float().contiguous())
    X=torch.cat(cols,1)*gamma[:,None]
    out=weight('lm_head.weight')
    mat=torch.cat([w.float()@X for w in out.split(2048)])
    def ids(t):return t.topk(5,dim=0).indices.T.tolist()
    def describe(index,a):
        return [[i,tk.decode([i],skip_special_tokens=False),float(mat[i,index])] for i in a]
    return [dict(high=describe(i,a),low=describe(i,b)) for i,(a,b) in enumerate(zip(ids(mat),ids(-mat)))]
def build(k):
    d=R/k;doc=read(R/f'{k}.json');anc=doc['anchor'];D=doc['model']['blocks']
    snap={Path(f).name:h for f,h in read(R/'verified.json').items()if (ROOT/f).parent==MODELS[k] and f.endswith(('safetensors','tokenizer.json','config.json'))}
    sid=hashlib.sha256(json.dumps(snap,sort_keys=True).encode()).hexdigest()
    run=f"P4762/{k}/"+sha(d/'plan.json')[:16]
    graph=read(d/'communities.json');f=dict(np.load(d/'scores.npz'));tgt=f['target']
    txt=read(R/'rows.json');tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    dec=lambda i:tk.decode([int(i)],skip_special_tokens=False)
    report=read(R/f'{k}_results.json');ci0=report['ci'];good=np.ones(N,bool);good[read(d/'audit.json')['topChanges']]=False
    hold=np.arange(T,M);hold=hold[good[hold]]
    nodes={};groups={};loc={};edges=[]
    def node(i):
        if i not in nodes:nodes[i]=dict(memberOf=[],discoveryTop16=graph['support'].get(i,0) if '/U' in i else None)
        return nodes[i]
    def register(label,ids,origin,arm=None):
        groups[label]=dict(ids=ids,origin=origin,arm=arm)
        for i in ids:node(i)['memberOf'].append(label)
    def ids(j,idx):return [f'B{j}/U{i}' for i in idx]
    def flat(obj):return [e for j,m in obj.items()for e in ids(j,m)]
    for a,b,n,w in graph['edges']:node(a);node(b)
    for n,c in enumerate(graph['communities'],1):
        label=f'P4762.C{n:02}'
        register(label,c['members'],'P4762', 'groupOff' if n==1 else None)
        groups[label].update(support=c['support'],fullMembers=c['all'])
        for i in c['all']:node(i)['cluster']=label
    register('P4762.matched',flat(graph['ctrl']),'P4762','groupCtrl')
    register('P4732.top128',ids(D-6,anc['rank128']),'P4732')
    register('P4732.trio',ids(D-6,anc['trio']),'P4732','trioOff')
    register('P4732.first',ids(D-6,anc['trio'][:1]),'P4732','soloOff')
    register('P4762.trioMatched',ids(D-6,graph['triCtrl']),'P4762','trioCtrl')
    register('P4752.shared',ids(D-4,anc['shared']),'P4752','attrOff')
    for a,m in anc['attr'].items():register('P4752.'+a,ids(D-4,m),'P4752')
    register('P4756.poly',flat(anc['poly']),'P4756–58','polyOff')
    for r in table(4752,k,'edges'):
        if r['kind']=='head mass':
            node('B'+r['layer']+'/H'+r['index']).setdefault('priorHeadMass',[]).append(r)
    for key,u in anc['route'].items():
        name=f'B{D-12}/H{u}';node(name)['route']=key
        register('P4733.'+key,[name],'P4733','routeOff' if key=='selected' else 'routeCtrl')
    for j in range(D-7,D):
        g=graph['group'].get(str(j),[])
        m=sorted(set(g+(anc['trio'] if j==D-6 else [])+(anc['shared'] if j==D-4 else [])+anc['poly'].get(str(j),[])))
        if not m:continue
        loc[j]=m
        block=np.load(d/f'B{j}.npz');v=block['members']
        for col,name in enumerate(ids(j,m)):
            z=v[:,:,col]
            def peak(i):
                return dict(row=int(i),text=txt[i]['text'],token=dec(tgt[i]),z=float(z[0,i]))
            node(name).update(column=col,high=peak(hold[z[0,hold].argmax()]),low=peak(hold[z[0,hold].argmin()]),
                meanAbsShiftHeadAndCtrl=[float(abs(z[0,hold]-z[b,hold]).mean()) for b in (1,2)],
                panelMean={tag:float(z[0,[i for i,r in enumerate(txt) if r['task']==tag and i>=T and good[i]]].mean()) for tag in ['natural',*tasks,'poly']})
    for name,couple in zip(flat(loc),structural(k,loc,tk),strict=True):node(name)['structural']=couple
    for group,record in groups.items():
        arm=record['arm']
        if not arm:continue
        a=A.index(arm);loss=f['lp'][:,0]-f['lp'][:,a]
        def row(i):
            return dict(id=int(i),text=txt[i]['text'],before=dec(tgt[i]),after=dec(f['ids'][i,a,0]),loss=float(loss[i]))
        edges.append(dict(source=group,target='next-token',arm=arm,lossCI=ci0[arm],strongest=row(hold[loss[hold].argmax()]),
              opposite=row(hold[loss[hold].argmin()]),panels={n:r['arms'][arm]for n,r in report['byPanel'].items()},evidence='ablation; no member attribution'))
    for group,tag in [('P4732.trio','Trio'),('P4762.C01','Group')]:
        edges.append(dict(source='P4733.selected',target=group,arm='route'+tag,rescueCI=ci0['med'+tag],vsControl=ci0['med'+tag+'Adv'],passed=report['verdict']['head'+tag]))
    release.mkdir(parents=True,exist_ok=True)
    result=dict(schema='native-1',run=run,model=k,snapshot=sid,position='prompt.last',step=0,zeroBased=True,scope='mlp.down_proj.input / attn.o_proj.input',
       evidence={'root':R.relative_to(ROOT).as_posix(),'modelFiles':snap,'freeze':read(d/'freeze.json'),'scores':sha(d/'scores.npz'),'inputs':sha(R/'rows.json')},
       groups=groups,nodes=nodes,links=edges,coAttribution=graph['edges'],validation=report['verdict'])
    dest=release/f'{k}.json'
    if dest.exists():assert read(dest)==result,dest
    else:write(dest,result)
    print(k,run,len(nodes),len(groups),len(graph['edges']),len(flat(loc)))
if __name__=='__main__':
    for k in (sys.argv[1:]or MODELS):build(k)
