from p4654_paths import *
def run(tag):
    p=stage(tag,3);check_write(B,20<<20)
    q=read(O53/'qualification.json');ds=q['dirs'];g=np.array([d['block']for d in ds])
    ci=lambda x:bootstrap(x,g)
    r=read(p/'spec.json')
    Y=np.load(p/'scores.npy').astype('d')
    result={};rows=[]
    for label,vals in [('margin',blue(Y)),('smooth',f(Y))]:
        for role,value in zip(('before','after','gain'),[vals[0],vals[1],vals[1]-vals[0]]):
            a={}
            for h in (8,26):
                for j,suffix in enumerate(['tail','prefix','both'],1):
                    by={}
                    truth=value[:,j]-value[:,0]
                    for idx,(x,y,layer,k)in enumerate(r):
                        if y==j and layer==h:by[k]=value[:,idx]-value[:,0]
                    by['sum']=by['q']+by['kv']
                    by['cross']=by['qkv']-by['sum']
                    if j!=1:by['within']=by['kv']-by['k']-by['v']
                    stats={key:dict(R=recovery(truth,d,g),signed=ci(d),abs=ci(abs(d)))for key,d in by.items()}
                    stats['actual']=dict(signed=ci(truth),abs=ci(abs(truth)))
                    a[str(h)+suffix]=stats
                    if label=='margin'and role=='gain':
                        print(tag,h,suffix,*[f"{k}={v['R'][0]:.3f}" for k,v in stats.items() if k not in ('actual','within','cross')])
                        for i,o in enumerate(ds):
                            rows.append(dict(index=i,target=q['items'][o['a']]['names'][0],block=g[i],donor=suffix,layer=h,
                                 truth=truth[i],**{k:(by[k][i]if k in by else '')for k in ['q','k','v','kv','qkv','sum','cross','within']}))
            result[label+'_'+role]=a
    dump(tag+'_reuse.csv',rows);write(B/(tag+'_reuse.json'),result)
if __name__=='__main__':run(sys.argv[1])
