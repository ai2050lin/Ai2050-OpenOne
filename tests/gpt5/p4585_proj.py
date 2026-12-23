"""Projection assessment and export for the corrected B19 experiment."""
from p4585_measure import *
def review():
    d=verify85('step3')
    check(d/'projected.npz',jsonread(d/'seal.json')['file'])
    sc=np.load(d/'scores.npz');pred=np.load(d/'projected.npz')
    def change(arm):return relative(margin(sc[arm][:,:,0])-margin(sc['base'])[:,None])
    observed=change('guard');orig=change('B19D');fc=relative(pred['pred'])
    central=relative(margin(sc['guard'][:,:,0])-margin(sc['guard'][:,:,1]))/2
    report={}
    fam=np.arange(len(orig))
    for k,i in zip(ROLES,range(12)):
        mean=lambda z:interval(z[:,:,i].mean(1),fam)
        report[k]=dict(raw=mean(orig),projected=mean(observed),pred=mean(fc),
                absBefore=mean(abs(orig)),absAfter=mean(abs(observed)),absRatio=float(abs(observed[:,:,i]).mean()/abs(orig[:,:,i]).mean()),
                worst=float(abs(observed[:,:,i]).max()),RMSE=float(np.mean((fc[:,:,i]-observed[:,:,i])**2)**.5))
    aggregate=dict(roles=report,central=sse_compare(fc,central,relative(baseline())),positive=sse_compare(fc,observed,relative(baseline())),
        aliasGap=interval((observed[:,:,3]-observed[:,:,9]).mean(1),fam),medianCost=float(np.median((pred['rate']/np.load(R85/'grad2/local/forecast.npz')['B19D_scale'])**.5)))
    save(R85/'protected.json',aggregate)
    print('no guard',np.round(orig.mean((0,1)),5))
    print('new',np.round(observed.mean((0,1)),5),'abs mean',np.round(abs(observed).mean((0,1)),5))
    print(aggregate['central'],aggregate['positive'],aggregate['aliasGap'],aggregate['medianCost'])
    print(report['near'])
    doc=jsonread(MAT);z=np.load(R85/'combined/scores.npz');ff=np.load(R85/'grad2/local/forecast.npz')
    with (R85/'interference.csv').open('w',encoding='utf-8',newline='')as f:
        w=csv.writer(f);w.writerow(['module','donor','neighbor','recipient','role','pred','plus','minus','central','old','new'])
        for name in ARMS+['guard']:
            src=sc if name=='guard' else z
            vals=src[name];old=relative(np.repeat(src['base'][:,None],2,1))
            up,down=[relative(vals[:,:,j])for j in range(2)]
            p=fc if name=='guard' else relative(ff[name])
            for u,idx in enumerate(doc['selected']):
                pair=doc['examples'][idx]
                for j in [0,1]:
                    a,b=pair[j]['id'],pair[j^1]['id']
                    for i,role in enumerate(ROLES):
                        v=(u,j,i)
                        hi,lo=margin(up[v])-margin(old[v]),margin(down[v])-margin(old[v])
                        w.writerow([name,a,b,a if i<6 else b,role,p[v],hi,lo,(hi-lo)/2,HUES[old[v].argmax()],HUES[up[v].argmax()]])
if __name__=='__main__':review()
