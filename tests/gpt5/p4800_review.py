from p4800_stats import *
def main():
    verify(R/'post.json')
    d,b,v,t,g,rows=data();gs=getsets(d)
    a=stage_rows('relay');teams=read(R/'relay/teams.json')
    assert teams['hash']==sha(R/'relay/nomination.npz')
    h=collections.defaultdict(dict);raw=[];match=[]
    with np.load(R/'relay/trace.npz')as ft:u=ft['unit'];size=ft['size'];signals=ft['source']
    with (R/'case_results.jsonl').open('a',encoding='utf8')as f:
        for j,x in enumerate(a):
            c=x['case'];k=x['arm'];r=d['receivers'][c]
            z,_,status=parse(x['text'],x['stop']);one=z[0]if status=='single'else None
            y=dict(idx=j,case=c,arm=k,seq=r['seq'],prompt=b[r['seq']]['prompt'],name=r['name'],slot=r['slot'],answer=x['text'],stop=x['stop'],status=status,one=one,label=r['color'],held=one==r['color'],exactText=x['tokens']==b[r['seq']]['tokens'],margin=x['margin'],gate=float(u[j,1]),up=float(u[j,2]),z=float(u[j,3]),setZ=float(u[j,4]),norm=float(size[j,0]),actualCtrl=float(size[j,1]))
            if k in g[c]:
                match.append(dict(case=c,k=k,same=v[g[c][k]['idx']]['tokens']==x['tokens'],error=abs(g[c][k]['margin']-x['margin'])))
            f.write(json.dumps(dict(stage='relay',trace=x,**y),ensure_ascii=False)+'\n')
            h[c][k]=y;raw.append(y)
    table('relay',raw)
    effects=[];errs=[]
    for panel,cs in gs.items():
        if not cs:continue
        for arm in ('original','team','resetGate','resetUp','active','full','block'):
            Z=[];M=[];inj=saved=new=0;G=[];U=[]
            for c in cs:
                for source in 'AB':
                    q=h[c];base=q[source*2];x=q[arm+source]if arm!='original'else base;ref=q['natural']
                    Z.append(abs(x['setZ']-ref['z']));M.append(abs(x['margin']-ref['margin']))
                    G.append(abs(x['gate']-ref['gate']));U.append(abs(x['up']-ref['up']))
                    if arm=='active':errs.append(abs(x['actualCtrl']/x['norm']-1))
                    inj+=not base['held'];saved+=not base['held']and x['held'];new+=base['held']and not x['held']
            effects.append(dict(panel=panel,arm=arm,n=len(Z),z=avg(Z),gate=avg(G),up=avg(U),margin=avg(M),hurt=inj,saved=saved,newLoss=new))
    table('mediation',effects)
    neurons=[]
    with np.load(R/'relay/nomination.npz')as f:
        for i,num in enumerate(f['pick']):
            delta=np.array([signals[h[c][k]['idx'],0,i]-signals[h[c][k]['idx'],2,i]for c in gs['exact']for k in ('AA','BB')])
            neurons.append(dict(unit=int(num),role='gate'if i<8 else 'up'if i<16 else 'control',sd=float(f['scale'][num]),rms=float(f['rms'][num]),norm=float(f['directions'][num]),gate=float(f['coeff'][0,num]),up=float(f['coeff'][1,num]),delta=avg(abs(delta))))
    table('native34',neurons)
    audit=dict(repeated=len(match),changed=sum(not q['same']for q in match),margin=max(q['error']for q in match),amp=max(errs),n=len(a));print(audit)
    print([x for x in effects if x['panel']=='exact'])
    write(R/'review.json',audit)
if __name__=='__main__':main()
