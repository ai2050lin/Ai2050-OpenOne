"""New natural baselines with exactly aligned spelling changes. No reference labels used in decoding."""
from contextlib import contextmanager,ExitStack
import p4475_panel as p
from p4475_panel import (BASE,h,oldn,mat,k,late,n,need,read,save,src,execute,file_sha,digest,validate_plan,lines,np,
     floats,natural,check_write,HERE,HUES,b,parent,logger,threadpool_limits,make,Counter,Tokenizer)
from p4464_score import word
ROOT=BASE/'natural';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='e6550767e8fa503df2ae18f48236424ed348353cae0c8df8576a5dacb0fe16ec'
RULE=('Freeze prior to natural outputs. Reuse P4470 NP then PN, same template, 11 basic hues and non-forced '
 'five-token maximum, quote newline eos. Pilot and main require unique first basic word >=65% and >=55% '
 'in either order for format. Strict = unique correct first and same full exact closed basic word. Report all '
 'including ties, order and pair intersection; stricter than only agreement. Within genus trivial same answer '
 'cannot solve both sides on different-colour pair. Compare against P4474 majority, genus-held name token '
 'similarity and within-genus majority excluding target taxon separately. Publish group accuracy, stable '
 'direction both correct in a given order. Require >=20 genera for graded intervention and >=8 same-colour '
 'controls per order; outside nomination families kept separate. No new truth assumption, training and synonyms '
 'not fully excluded. CUDA BF16 12GiB RAM9GiB 10GiB disk 2700s. All 41 endpoints and full hs28, pre-O heads '
 'and selected gate/up/product and column outputs for mechanistic tests. No tuning thresholds later.')
def design():
    q=read(p.D/'pool.json')
    return make(__file__,'natural','P4475 同属异色新学名的自然花色与四连接原生基线',
      '固定属名和词元长度后，模型仍能在两个顺序中区分至少20属的不同花色。',
      '只改变学名种加词，比较自然首词与闭合完整词。',RULE,q,dict(ref=REF,seed=4440),
      [],True,list(range(41)),'Natural 4 positions, saved hs28 prefix and selected query projections.',5)
def prior():
    need(file_sha(p.D/'index.json')==REF and read(p.D/'conclusion.json')['ok'],'panel')
    b.prior(p);p.prior()
HEAD={28:[6,7],30:[5,6]}
NEURON={30:[5711,5712],31:[2063,2064]}
def run(q,s):
    import torch as t
    import p4464_cuda as gpu,p4440_order as old
    from p4469_cuda import memory
    save(D/'questions.json',q)
    prev=old.Stream;old.shared=memory
    class Stream(prev):
        @contextmanager
        def block(self,l):
            with super().block(l) as layer:
                tag='main' if (D/'main_hs00.npy').exists() else 'pilot'
                dest=D/f'{tag}_{l}.npz'
                if l not in (28,30,31) or dest.exists():
                    yield layer
                    return
                fields={};weights={}
                def cap(label,span,pre=False):
                    fields[label]=[]
                    def hook(_,args,out=None):
                        x=args[0] if pre else out
                        fields[label].append(old.bits(x if label=='prefix' else x[:,-1,span]))
                    return hook
                with ExitStack() as stack:
                    if l==28:stack.enter_context(layer.register_forward_pre_hook(cap('prefix',None,True)))
                    if l in HEAD:
                        sl=slice(128*HEAD[l][0],128*(HEAD[l][-1]+1))
                        op=layer.self_attn.o_proj
                        stack.enter_context(op.register_forward_pre_hook(cap('head',sl,True)))
                        weights['o']=old.bits(op.weight[:,sl])
                    if l in NEURON:
                        a=layer.mlp;sl=slice(NEURON[l][0],NEURON[l][-1]+1)
                        for label,mod in [('gate',a.gate_proj),('up',a.up_proj)]:
                            stack.enter_context(mod.register_forward_hook(cap(label,sl)))
                        stack.enter_context(a.down_proj.register_forward_pre_hook(cap('z',sl,True)))
                        weights['down']=old.bits(a.down_proj.weight[:,sl])
                    yield layer
                size=sum(x['stage']==tag for x in q['cases'])
                out={}
                for key,x in fields.items():
                    y=np.concatenate(x)
                    need(np.array_equal(y[:64],y[-64:]),'copy')
                    if key=='prefix':np.save(D/f'{tag}_prefix.npy',y[:size])
                    else:out[key]=y[:size]
                np.savez(dest,**out,**weights)
    old.Stream=Stream;gpu.ok=oldn.gate;gpu.D=D;gpu.PLAN=ROOT/'plan.json';gpu.PF=PF
    try:gpu.run(q)
    finally:old.Stream=prev
def baselines(rows):
    ref=[x for x in k.data()['cases'] if x['field']=='flower']
    maj=Counter(x['gold'] for x in ref if x['role']=='anchor').most_common(1)[0][0]
    names={x['noun']:x for x in ref if x['name']=='scientific'}
    out={}
    for x in rows[::4]+rows[1::4]:
        sims=[];common=k.p.toks(x)
        for v in names.values():
            if x['genus']==v['genus']:continue
            tok=k.p.toks(v);sims.append((len(common&tok)/len(common|tok),v['noun'],v['gold']))
        other=[v['gold'] for v in rows if v['order']=='NP' and v['genus']==x['genus'] and v['noun']!=x['noun']]
        def mode(y):
            c=Counter(y)
            return min(c,key=lambda i:(-c[i],i!=maj,i)) if c else maj
        out[x['noun']]=dict(major=maj,spelling=mode([i for z,_,i in sorted(sims,reverse=True)[:5]]),others=mode(other))
    return out
def score(q,s,first):
    need(q==read(D/'questions.json'),'questions')
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'));tab=[];report={};stats=[]
    for stage in ('pilot','main'):
        rows=[v for v in q['cases'] if v['stage']==stage]
        prefix=np.load(D/f'{stage}_prefix.npy',mmap_mode='r')
        need(np.array_equal(prefix[:,-1],np.load(D/f'{stage}_hs28.npy')[:,3]),'prefix')
        data=np.load(D/f'{stage}_base.npz')['scores']
        seq=read(D/f'{stage}_words.json')['tokens'];pred=b.color(data,q)
        gate=oldn.gate(data,q);need(gate==read(D/f'{stage}_gate.json'),'gate')
        report[stage]=gate
        kb=baselines(rows)
        hits=[]
        for j,(x,w,y) in enumerate(zip(rows,seq,pred,strict=True)):
            text,closed,c=word(w,tok)
            need(w[0]==int(data[j,11]),'first')
            hits.append(bool(y==c==x['gold'] and closed))
            tab.append(dict(case_id=x['case_id'],stage=stage,name=x['noun'],family=x['family'],genus=x['genus'],index=j,
               panel=x['panel'],pair=x['pair'],order=x['order'],gold=x['gold'],first=int(y),word=c,actual=text,strict=hits[-1],**kb[x['noun']]))
        ss=tab[-len(rows):]
        for kind in ('diff','same'):
            for split in ('all','unseen','seen','unseen876'):
                use=[i for i,v in enumerate(rows) if v['panel']==kind and (split=='all' or (not v['unseen'] if split=='seen' else v[split]))]
                if not use:continue
                ok=np.array(hits)[use].reshape(-1,2,2);yes=ok.all(2)
                gg=np.array([rows[i]['genus'] for i in use[::4]])
                v=dict(stage=stage,panel=kind,split=split,n=len(use),both=int(yes.all(1).sum()),either=int(yes.any(1).sum()),
                    np=int(yes[:,0].sum()),pn=int(yes[:,1].sum()),ng=np.unique(gg[yes[:,0]]).size,pg=np.unique(gg[yes[:,1]]).size,
                    correct=int(ok.sum()),accepted=sum(rows[i]['accepted'] for i in use)//2,
                    **{a:sum(ss[i][a]==ss[i]['gold'] for i in use) for a in ['major','spelling','others']})
                stats.append(v);report[stage+kind+split]=v
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,10)
