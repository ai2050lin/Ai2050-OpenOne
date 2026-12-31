from p4798_stats import *
def main(stage='fixed'):
    verify(R/'lock.json');atlas.mkdir(exist_ok=True,parents=True)
    b=verified('base');data=verified(stage);doc=read(R/'test.json');groups=groupids(doc,b)
    table('baseline',[{k:v for k,v in x.items()if k in 'seq name entity family form slot label old seenFamily food fresh prompt text stop at state'.split()}for x in b])
    with np.load(R/stage/'trace.npz')as f:tr={k:f[k]for k in f}
    with np.load(R/stage/'qkv.npz')as f:q={k:f[k]for k in f}
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    g=collections.defaultdict(dict);records=[];comp=[]
    for j,x in enumerate(data):
        a=b[x['seq']];i=x['case'];k=x['arm'];pair=i//2
        assert x['seq']==doc['pairs'][pair]+i%2
        col,_,state=parse(x['text'],x['stop'])
        assert x['target']==a['tokens'][0] and tok.decode(x['tokens'])==x['text']
        y=dict(row=j,case=i,pair=pair,seq=x['seq'],arm=k,name=a['name'],root=a['entity'],form=a['form'],part=a['slot'],label=a['label'],primary=pair in groups['primary'],same=pair in groups['same'],prompt=a['prompt'],position=int(q['p'][i]),original=a['text'],answer=x['text'],stop=x['stop'],state=state,
            held=state=='single'and col==[a['label']],other=state=='single'and col==[b[x['seq']^1]['label']]and pair not in groups['same'],switch=state=='single'and col!=[a['label']],exact=x['tokens']==a['tokens']and x['stop']==a['stop'],
            score=x['score'],against=x['score']-x['margin'],margin=x['margin'],target=tok.decode([x['target']]),rival=tok.decode([x['competitor']]),change=float(tr['out'][j].sum()))
        y['dm']=0. if k=='natural'else y['margin']-g[i]['natural']['margin']
        g[i][k]=y;records.append(y)
    table('answers',records)
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for x in b:f.write(json.dumps(dict(stage='base',trace=x),ensure_ascii=False)+'\n')
        for x,y in zip(data,records):f.write(json.dumps(dict(stage=stage,trace=x,**y),ensure_ascii=False)+'\n')
    fails=[i for i in g if not g[i]['natural']['exact']]
    print('replay',len(g),fails)
    assert not fails
    for i in g:
        y=g[i]['natural']
        for k,head in enumerate([15,6]):
            a=q['N'][i,k];l=q['L'][i,k];dn=q['N'][i^1,k]-a;dl=l-q['L'][i^1,k]
            comp.append(dict(case=i,pair=i//2,name=y['name'],form=y['form'],part=y['part'],head=head,primary=y['primary'],N=a,L=l,prob=expit(a-l),dN=dn,minusDL=dl,oppose=int(dn*dl<0),weaken=int(abs(dn+dl)<abs(dn)),gapC=np.linalg.norm(q['C'][i,k]-q['C'][i^1,k]),gapU=np.linalg.norm(q['U'][i,k]-q['U'][i^1,k]),dLscore=g[i]['L'+str(head)]['dm'],dCscore=g[i]['C'+str(head)]['dm']))
    table('heads',comp)
    def aggregate(pairs):
        ids=[2*a+j for a in pairs for j in (0,1)]
        if not ids:return {}
        resp={}
        for k in g[0]:
            vals=[g[i][k]for i in ids]
            resp[k]=dict(held=sum(v['held']for v in vals),both=sum(g[i*2][k]['held']and g[i*2+1][k]['held']for i in pairs),
                switched=sum(v['switch']for v in vals),other=sum(v['other']for v in vals),exact=sum(v['exact']for v in vals),
                dm=float(np.mean([v['dm']for v in vals])),mad=float(np.mean([abs(v['dm'])for v in vals])))
        def recovery(k,v):
            bad=[i for i in ids if not g[i][k]['held']]
            return dict(n=len(bad),saved=[i for i in bad if g[i][v]['held']],lost=[i for i in ids if i not in bad and not g[i][v]['held']])
        rr={k+'_'+v:recovery(k,v) for k,vs in [('dropBoth',['injFix','injWrong','injCtrl','injGate','injUp']),('injOff',['injFix','injWrong','dropBoth']),('ablate',['replay','swap']),('L',['LC']),('C',['LC']),('LC',['L','C'])] for v in vs}
        a=np.array([[comp[i*4+h]['oppose']for h in range(2)]for i in pairs])
        win=int(sum(a[:,0]>a[:,1]));loss=int(sum(a[:,0]<a[:,1]))
        p=binomtest(win,win+loss).pvalue if win+loss else 1.
        return dict(n=len(ids),nRoot=len(set(g[i]['natural']['root']for i in ids)),oppose=a.sum(0).tolist(),win=win,loss=loss,p=float(p),delta=(win-loss)/len(pairs),arms=resp,recovery=rr)
    out={k:aggregate(v)for k,v in groups.items()}
    roles=[];nodes=[];te=doc['groups'];e={}
    for j,tm in te.items():
        z=tr['nodes'+j]
        assert np.max(abs(z[:,0]*z[:,1]-z[:,2]))<.01
        act=lambda i,k:z[g[i][k]['row']]
        for n in range(16):
            row=dict(block=j,unit=tm['sel'][n],control=tm['ctrl'][n],trainDelta=tm['effect'][n],trainRMS=tm['rms'][n],controlRMS=tm['matched'][n])
            for scope,pairs in groups.items():
                values=np.array([act(i*2,'natural')[:,n]-act(i*2+1,'natural')[:,n]for i in pairs])
                row[scope+'Mean']=values[:,2].mean();row[scope+'Sign']=float(np.mean(values[:,2]*tm['effect'][n]>0))
                row[scope+'ControlMean']=values[:,4].mean()
            roles.append(row)
        for x in records:
            if x['arm'] not in ['natural','C','L','LC','drop15','drop6','dropBoth','injFix','injWrong','injUp','injGate','swap','active','ablate','injOff']:continue
            for n in range(16):
                ga,up,v,r,co,co1=z[x['row'],:,n]
                nodes.append(dict(case=x['case'],row=x['row'],arm=x['arm'],block=j,unit=tm['sel'][n],gate=ga,up=up,z=v,written=r,control=tm['ctrl'][n],zControl=co,controlWritten=co1))
        for scope in ['primary','distinct','same']:
            idx=groups[scope]
            def norm(u):return np.linalg.norm(u,axis=-1)
            diff=np.array([act(2*i,'natural')-act(2*i+1,'natural')for i in idx])
            response={}
            for arm in ('C','L','LC','drop15','drop6','dropBoth'):
                v=np.array([act(i,arm)-act(i,'natural')for t in idx for i in (2*t,2*t+1)])
                response[arm]=[float(norm(v[:,a]).mean())for a in [0,1,2,4]]
            e[j+scope]=dict(match=float((diff[:,2]*tm['effect']>0).mean()),gap=float(norm(diff[:,2]).mean()),ctrlGap=float(norm(diff[:,4]).mean()),response=response)
    table('units',roles);table('nodes',nodes)
    i0=groups['primary']
    summary=dict(groups=groups,summary=out,neurons=e,errors={k:float(u)for k,u in tr.items()if not u.ndim},replayFail=fails,cases=len(g),branches=len(data),natural=len(b),eligible=len(doc['eligible']),nodes=len(nodes))
    write(R/'stats.json',summary)
    print('head',[(k,v['n'],v['oppose'],v['win'],v['loss'],round(v['p'],4))for k,v in out.items()])
    for k,r in out['distinct']['arms'].items():print(k,r['held'],r['other'],round(r['mad'],4),out['primary']['arms'][k]['held'],out['same']['arms'][k]['held'])
    print('checks',summary['errors'])
if __name__=='__main__':main()
