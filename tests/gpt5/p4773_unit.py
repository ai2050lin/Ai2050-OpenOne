"""Score single-unit arm transitions and audit all vocabulary competition."""
import p4773_stats as st
from p4773_stats import *
def compute():
    v=read(R/'single_input.json');rs=v['rows'];names=read(R/'single/arms.json')
    fs=[np.load(R/f'single/part{i}.npz') for i in [0,384,768]]
    def join(k):return np.concatenate([x[k]for x in fs],axis=int(k in ['z','g','u']))
    z=join('z');g=join('g');u=join('u')
    w=join('ids')[:,:,0];s=join('option');rm=join('rms')
    ix=np.arange(len(rs));ans=tok[[voc.index(r['answer'])for r in rs]]
    m=s[:,:,0]-s[ix,:,[voc.index(r['right'])for r in rs]]
    err=abs(m-m[:,:1]);sw=w!=w[:,:1];ok=w==ans[:,None]
    main=[json.loads(line)for line in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    orig=[json.loads(line)for line in (old/'transfer_case_results.jsonl').read_text('utf8').splitlines()]
    assert np.array_equal(w[:768,:2],[[main[r['sourceRow']]['winners'][j(k)]for k in ['clean','joint']]for r in rs[:768]])
    assert np.array_equal(w[:768,names.index('predict')],[main[r['sourceRow']]['winners'][j('predict')]for r in rs[:768]])
    assert np.array_equal(w[768:,0],[orig[r['sourceRow']]['winners'][0]for r in rs[768:]])
    D=np.load(M/'part448.npz')['direct'];out=s*rm[:,:,None]
    pred=join('prediction')
    for a,k in [(9,'off'),(25,'ctlOff')]:
        assert abs(out[:,0]-out[:,names.index(k)]-z[0,:,a,None]*D[:,a]).max()<.001
    assert abs(out[:,8]-out[:,1]-pred[:,:1]*D[:,9]).max()<.001
    assert abs(out[:,7]-out[:,9]-out[:,8]+out[:,1]).max()<.001
    st.clusters=np.array([r['origin']+r.get('group',r.get('domain',''))+str(r['slot']) for r in rs])
    with (R/'single_case_results.jsonl').open('w',encoding='utf8')as fp:
        for i,r in enumerate(rs):
            fp.write(json.dumps(dict(original=r,row=int(i),ids=v['seq'][i],run=run+'/single',winners=w[i].tolist(),margin=m[i].tolist(),hit=ok[i].tolist()))+'\n')
    results={};q=names.index
    for name,i in [('AB',ix[:768]),('XY',ix[768:])]:
        summary=results[name]=dict(n=len(i),unit=7212,matched=3575)
        summary['activation']={}
        for h0,ii in [('copy',i[::2]),('topic',i[1::2])]:
            summary['activation'][h0]={k:dict(gate=float(g[t,ii,9].mean()),up=float(u[t,ii,9].mean()),z=float(z[t,ii,9].mean()),negative=int((z[t,ii,9]<0).sum()))for t,k in enumerate(['clean','joint'])}
        summary['arms']={}
        for h,k in enumerate(names):
            saved=int((sw[i,1]&~sw[i,h]).sum());hurt=int((~sw[i,1]&sw[i,h]).sum())
            summary['arms'][k]=dict(mae=float(err[i,h].mean()),correct=int(ok[i,h].sum()),flips=int(sw[i,h].sum()),saved=saved,harm=hurt,
                                      both=int((ok[i[::2],h]&ok[i[1::2],h]).sum()),lostGold=int((ok[i,1]&~ok[i,h]).sum()))
        for k,controls in [('restore',['joint','ctlRestore']),('only7212',['joint','negative','mean'])]:
            a=summary['arms'][k];a['improve']={c:ci(err[:,q(c)]-err[:,q(k)],i)for c in controls}
            a['passed']=bool(all(x[1]>0 for x in a['improve'].values())and a['saved']>a['harm'])
        print(name,summary['activation'])
        print([(k,round(a['mae'],3),a['flips'],a['correct'],a['both'],a.get('passed'))for k,a in summary['arms'].items()])
    write(R/'single_conclusion.json',results)
    write(release/'7212.json',dict(run=run+'/single',arms=names,unit=7212,control=3575,direct=D[:,9].tolist(),words=voc,results=results,
            evidence={f:sha(R/f)for f in ['single_seal.json','single_conclusion.json','single_case_results.jsonl','single/done.json']}))
if __name__=='__main__':compute()
