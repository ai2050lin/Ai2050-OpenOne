from p4593_heads import *
def forecast(d,p):
    A,Ac,B,amp=read(d)
    stats={};tests={}
    def run(key,z,arm):
        target=dc(z)
        simple=['zero','role','lex']
        arm={k:cent(v.astype(float)) for k,v in arm.items()}
        arm['zero']=target*0
        err={k:loss(target-v)for k,v in arm.items()}
        summary={k:ci(1-(WTS@v)/(WTS@err['zero']))for k,v in err.items()}
        row=gain93(err['emb'],{k:err[k]for k in simple})
        if key in ['factor_mass','direct_end']:tests[key]=row
        stats[key]=dict(gains=summary,best=row)
    for k,a0,j in [('raw',A,'A'),('mass',Ac,'Ac')]:
        arm={n:p[n+'_'+k].astype(float)for n in ['lex','emb']}
        arm['role']=p['role'+k]
        arm['trueSelection']=cut(obtain(a0,p['emb_B']))
        arm['trueContent']=cut(obtain(p['emb_'+j],B))
        arm['untruncated']=dc(obtain(p['emb_'+j].astype(float),p['emb_B'].astype(float)))
        arm['trueBoth']=cut(obtain(a0,B))
        run('factor_'+k,local(d,8)[int(k=='mass')],arm)
    for k in ['raw','mass','equal','8','20','26','32','end']:
        if k=='end':z=cent(np.load(d/'scores.npz')['y'].reshape(360,6,6,11).astype(float))
        elif k.isdigit():z=local(d,int(k))[5]
        else:z=local(d,8)[['raw','mass','equal'].index(k)]
        run('direct_'+k,z,{n:p[n+k]for n in ['role','lex','emb']})
    for k,a in [('A',A),('Ac',Ac),('B',B)]:
        z=a-a.mean(1,keepdims=True);z=cent(z)if k=='B'else z
        row={}
        for m in ['lex','emb']:
            b0=p[m+'_'+k].astype(float);v=b0-b0.mean(1,keepdims=True)
            if k=='B':v=cent(v)
            row[m]=ci(1-(WTS@loss(z-v))/(WTS@loss(z)))
        stats[k]=row
    holm(tests)
    save(D/'forecast.json',dict(stats=stats,tests=tests))
    print(tests,stats['factor_mass'],stats['Ac'],stats['B'])
if __name__=='__main__':forecast(*start(sys.argv[1]))
