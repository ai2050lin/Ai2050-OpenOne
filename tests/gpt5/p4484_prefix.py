"""Length-matched color prompts; predictions reuse the frozen early name decoder, no new fit."""
from contextlib import ExitStack
import re
import p4484_align as a
from p4484_map import *
ROOT=BASE/'prefix';D=ROOT/'local';PF=ROOT/'preflight.json'
PRE='c7e68d67c76f51ba8eadf3f71fcdcf496d1dcfa365a36f3add2f3004ca5ad95e'
MODES=['record','information','color','part']
K=15
RULE=('P4478 old subjects new length-matched English forms. All score only color; header record and information '
 'do not mention color before name. color specifies task only. part specifies task and plant part. '
 'One header token differs between adjacent conditions. NP twins differ only by single later flower/fruit token '
 'in first three forms, identical active and padded positions. Test exact pre-cue equality through all 41 '
 'boundaries for name last token. Native BF16 hs15 frozen before new test; retain unique endpoints only plus '
 'terminal 28/H6 and 30/H5, B34 g,u,z and 16 score fields. Storage constrained; all other boundaries log '
 'equality and norms for replay. Pilot first eight dev dyads, then 85 same-reference dyads. Gate first full '
 'vocab unique color >=.65 per frame and >=.55 by part and naming system. Explicit prediction with OLD NP '
 'ridge trained on 47 disjoint genera, fixed across new conditions; no later target or source states supplied. '
 'Primary record cross-species contrast of centered color masses R>.10 and gain>=.05 lower>0 vs OLD lexical, '
 'last, mean and zero. Compare condition forecasts on identical record target, paired R gain>.05 lower>0 for '
 'color advance over both neutral frames and part advance over color. Separate own-frame, swapped-name, '
 'head and unit controls. Family bootstrap seed4475, 4000. Exposed taxa. GPU 2700s, 1GiB reserve, <32MiB.')
def build():
    q=dataset(fresh);v,f=layout();tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    allrows=[]
    for phase,where in [('pilot',slice(0,8)),('main',slice(47,None))]:
        u=v[0,where].transpose(3,0,1,2).flatten();N=len(u)
        for k in MODES:
            for j,i in enumerate(u):
                t=q['cases'][i];name=t['noun'];part=t['field']
                hdr='Plant '+('color' if k=='part' else k)+'\nFocus: '+(part if k=='part' else 'plant')+'\nPlant name:\n'
                tail='\nWhat is the usual color of its '
                tx=hdr+name+tail+part+'? Give one English color word.\nThe answer is "'
                en=tok.encode(tx,add_special_tokens=False)
                def span(beg,w):
                    st=[a for a,(l,r0) in enumerate(en.offsets) if l<beg+len(w) and r0>beg]
                    need(tok.decode([en.ids[a] for a in st]).strip()==w,'span')
                    return st
                ns=span(len(hdr),name);ps=span(len(hdr+name+tail),part)
                need(len(ps)==1 and max(ns)<min(ps) and len(en.ids)<=64 and tok.decode(en.ids)==tx
                      and not set(re.findall('[a-z]+',tx.lower()))&set(HUES),'text')
                allrows.append(dict(case_id=phase+'.'+k+'.'+str(j),stage=phase,frame=k,index=j,text=tx,ids=en.ids,
                    pos=[ns[-1],len(en.ids)-1],spans=dict(N=ns,P=ps),
                    **{w:t[w] for w in ['genus','family','field','name','taxon','noun','sources','gold','code']}))
        rows=allrows[-4*N:]
        dist=lambda x,y:sum(a!=b0 for a,b0 in zip(x['ids'],y['ids'],strict=True))
        for j in range(N):
            xs=rows[j::N];need(all(dist(x,y)==1 and x['pos']==y['pos'] for x,y in zip(xs,xs[1:])),'header')
            if j<N//2:
                for k,x in enumerate(xs):
                    y=rows[k*N+j+N//2];cut=x['pos'][0]+1
                    need(dist(x,y)==1+int(k==3) and x['pos']==y['pos'] and
                        (x['ids'][:cut]==y['ids'][:cut])==(k!=3),'part condition')
    need(len(allrows)==len({v['text'] for v in allrows})==2976,'unique')
    return dict(q,cases=allrows)
def design():
    return init(__file__,'prefix','中性物名与提前给出颜色或部位的等长新问法',
        '物名尚未见属性时，也具备跨科预报分差的线索，提前提示能进一步改善。',
        '保留原选择与原算子，换单词控制任务时间，逐边界检验同前缀。',
        RULE,build(),dict(parent=PRE,depth=K,modes=MODES),['p4484_map.py','p4484_align.py'],True,
        boundary='Name last hs15, other boundaries parity; answer heads, 9998 and color.')
def prior():
    b.prior(a);need(file_sha(a.D/'index.json')==PRE and read(a.D/'conclusion.json')['depth']==K,'frozen')
    origin();prev.source(fresh,[f'main_hs{K:02d}.npy'])
def checkgate(raw,q,rows):
    good=b.color(raw,q)>=0;out={}
    for k in MODES:
        y=good[[v['frame']==k for v in rows]]
        parts=y.reshape(2,-1,2).mean(1)
        out[k]=dict(rate=float(y.mean()),by=parts.tolist(),passed=bool(y.mean()>=.65 and parts.min()>=.55))
    return out
def run(q,s):
    save(D/'questions.json',q)
    t,old,log=base.n.runner(D,2700,12);t.backends.cuda.matmul.allow_tf32=False
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices'];ids=t.arange(8,device='cuda')
        for step,phase in enumerate(['pilot','main']):
            rows=[x for x in q['cases'] if x['stage']==phase]
            N=len(rows);need(N%8==0,'batch')
            st=[];meta=[];fields={};norms=[]
            for i in range(0,N,8):
                y,mask,rot,pos=old.inputs(net,rows[i:i+8]);st.append(y);meta.append((mask,rot,pos[:,0]))
            def capture(l):
                x=t.cat([v[ids,j] for v,(_,_,j) in zip(st,meta)]).view(4,2,N//8,-1)
                need(t.equal(x[:3,0],x[:3,1]),'causal '+str(l))
                norms.append(x.float().norm(dim=-1).cpu().numpy())
                if l==K:
                    np.save(D/(phase+'_name.npy'),old.bits(t.cat([x[:,0],x[3:4,1]])))
            capture(0)
            def spy(k,sl,pre=False):
                fields[k]=[]
                def hook(mod,args,val=None):
                    fields[k].append((args[0] if pre else val)[:,-1,sl].clone())
                return hook
            for l in range(40):
                with net.block(l) as layer,ExitStack() as ctx:
                    if l in HEAD:
                        start=128*HEAD[l]
                        ctx.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(spy(str(l),slice(start,start+128),True)))
                    if l==34:
                        ml=layer.mlp
                        for k,mod in [('gate',ml.gate_proj),('up',ml.up_proj)]:
                            ctx.enter_context(mod.register_forward_hook(spy(k,9998)))
                        ctx.enter_context(ml.down_proj.register_forward_pre_hook(spy('z',9998,True)))
                    st=[old.apply(layer,y,mask,rot) for y,(mask,rot,_) in zip(st,meta)]
                capture(l+1)
                if l%4==3:log(phase+str(l),step*41+l+1,82)
            out=t.cat([y[:,-1] for y in st]);del st
            scores=base.util.logits(t,net,out[:,None,:])[:,0]
            np.savez(D/(phase+'_raw.npz'),scores=scores,norms=np.array(norms),**{k:old.bits(t.cat(u)) for k,u in fields.items()})
            gate=checkgate(scores,q,rows);save(D/(phase+'_gate.json'),gate)
            need(all(v['passed'] for v in gate.values()),'format '+phase)
            log(phase+' gate',step*41+41,82)

def hold(raw,hidden):
    V,F=layout();x=unit(diff(input0(K,V)[:47]))
    labels=targets();preds={}
    f=F[47:];test={}
    for key,Y in labels.items():
        data=center(raw['scores']) if key=='color' else f64(raw[key])
        data=data.reshape(4,2,85,2,2,-1)
        test[key]=np.stack([np.stack([diff(z[j]) for j in range(2)],1) for z in data])
        pred0=[]
        for j in range(4):
            est=[]
            for part in range(2):
                X=hidden[4 if j==3 and part==1 else j].reshape(85,2,2,-1)
                est.append(ridge(x,unit(diff(X)),Y[:94,part]))
            pred0.append(np.stack(est,1))
        preds[key]=np.stack(pred0)
    return test,preds,f
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(read(D/'questions.json')==q,'questions')
    for phase in ['pilot','main']:
        rows=[u for u in q['cases'] if u['stage']==phase]
        raw=dict(np.load(D/(phase+'_raw.npz')));X=f64(np.load(D/(phase+'_name.npy')))
        gate=checkgate(raw['scores'],q,rows);h=raw['norms']
        need(gate==read(D/(phase+'_gate.json')) and all(v['passed'] for v in gate.values()) and
            np.isfinite(raw['scores']).all() and np.array_equal(h[:,:3,0],h[:,:3,1]) and
            np.isfinite(h).all() and len(h)==41,'raw')
        need(np.allclose(np.linalg.norm(X,axis=-1),np.concatenate([h[K,:,0],h[K,3:,1]]),rtol=1e-5),'native')
    test,preds,f=hold(raw,X)
    rep={};stats=[];ref=np.load(a.D/'predictions.npz')
    for key,T in test.items():
        w=grouped(T[0]);P=preds[key];tests={}
        for k,y in zip(MODES,P):
            i=MODES.index(k);res=trial(T[0],y,f);swap=trial(T[0],twins(y),f)
            own=trial(T[i],y,f)
            stats.append(dict(target=key,mode=k,neutral=res['R'][0],lo=res['R'][1],hi=res['R'][2],
                own=own['R'][0],swap=swap['R'][0],match=0.5*(float(pair(X[i].reshape(85,2,2,-1)).mean())+
                 float(pair(X[4 if i==3 else i].reshape(85,2,2,-1)).mean()))))
        for k in ['mean','char','last']:
            tests[k]=flow.prev.test_forecast(w,grouped(P[0]),grouped(ref[key+'_'+k]),f)
        tests['zero']=trial(T[0],P[0],f)
        tests['passes']=all(t['passed'] for t in tests.values())
        for j,i in [(0,2),(1,2),(2,3)]:
            z=flow.prev.test_forecast(w,grouped(P[i]),grouped(P[j]),f)
            tests[MODES[i]+'_'+MODES[j]]=z
        rep[key]=tests
    pick=b.color(raw['scores'],q).reshape(4,680)
    rep['same_as_record']=(pick==pick[0]).sum(1).tolist()
    tab=[dict(case=rows[i]['case_id'],taxon=rows[i]['taxon'],noun=rows[i]['noun'],field=rows[i]['field'],
              gold=rows[i]['gold'],choices=pick[:,i].tolist()) for i in range(680)]
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
