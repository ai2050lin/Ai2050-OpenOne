from p4657_stats import *
grid=np.array([-.5,-.25,.25,.5])
if __name__=='__main__':
    check_write(B,2<<30)
    assert not (B/'doseplan.json').exists() and not (B/'q4').exists()
    files=[Path(__file__),B/'dose.md',B/'bridge.md',B/'forecast.json',Path(__file__).with_name('p4657_dose.py')]
    for tg in tags:
        c=B/(tg[0]+'3')
        for k,h in read(c/'done.json').items():assert sha(c/k)==h
        z=np.load(c/'scores.npy').astype(float)
        spec=read(c/'spec.json')
        def err(k):return sq(cen(z[spec.index(k)]-z[0]))
        e=err('pairErase');p=err('pairAlias');q=err('pairWrong')
        a=grid[:,None,None]
        f=B/(tg+'_dosepred.npy')
        np.save(f,a*(q-p)/2+a*a*(e-(p+q)/2))
        files.extend([f,c/'done.json'])
    write(B/'doseplan.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    print(time.strftime('%F %T'),sha(B/'doseplan.json'))
