"""Read back counts, signed margins, locks, identifiers, controls and artifact integrity."""
from p4692_effect import *
from PIL import Image
def audit():
    old.verify(B/'seal.json')
    old.verify(B/'prediction_lock.json')
    last=''
    for tag in models:
        for folder in [tag[0]+'t',tag[0]]:
            d=verify(folder)
            plan=read(d/'plan.json')
            log=(d/'progress.log').read_text()
            assert plan['offline'] and plan['start']>=last and 'complete 100/100'in log
            last=log.splitlines()[-1][:19]
            stats=read(d/'audit.json')
            assert max(stats['errors'].values())<.005
            print(folder,plan['start'],last,stats,max(float(x)for x in re.findall('peak=([0-9.]+)',log)),max(float(x)for x in re.findall('shared=([0-9.]+)',log)))
        assert log.index(' B13 ')<log.index(' locked ')<log.index(' B14 ')
        lock=read(d/'lock.json')
        assert lock['train']==sha(B/(tag[0]+'t')/'done.json')
        assert all(sha(d/f'f{k}.npy')==h for k,h in lock['features'].items())
        assert lock['digest']==sha(d/'forecast.npz')
        known=read(B/f'{tag}_known.json')
        names=read(B/f'{tag}_names.json')
        fresh=read(B/f'{tag}_new.json')
        assert not set(r['word']for r in fresh)&set(r['word'] for r in known)
        def pieces(r):return r['ids'][r['lo']:r['hi']]
        for j,r in enumerate(names):
            q=names[r['wrong']]
            assert r['obj']==names[j^1]['obj']!=q['obj'] and r['gold']==q['gold'] and r['group']==q['group']
            assert set(pieces(r)).isdisjoint(pieces(names[j^1])+pieces(q))
            assert r['matched']==(len(pieces(q))==len(pieces(names[j^1])))
        train=B/(tag[0]+'t')
        source=np.load(train/'arms.npz')
        recipients=np.load(train/'rec.npy')
        effect=read(B/f'{tag}_effect.json')
        for mode,group,color in [('different',True,False),('like',True,True),('outside',False,True)]:
            movements=[]
            for i,j in enumerate(recipients):
                r=known[j]
                q=known[r[mode]]
                assert len(pieces(r))==len(pieces(q)) and (q['group']==r['group'])==group and (q['winner']==r['winner'])==color
                a,b=r['winner'],known[r['different']]['winner']
                movement=source[mode+'_full'][i].astype(float)-source['base'][j]
                movements.append(movement[b]-movement[a])
            assert abs(np.mean(movements)-effect['states'][mode]['movement']['value'][0])<.005
        z=np.load(d/'arms.npz')
        p=np.load(d/'forecast.npz')
        stats=read(B/f'{tag}_score.json')
        n=len(fresh)
        y=z['base'][:n].astype(float)
        alt=z['cycle_full'].astype(float)
        def margins(x):return np.stack([x[:,i]-x[:,j]for i in range(11)for j in range(i+1,11)],1)
        for key in p.files:
            if key.endswith('_55'):continue
            assert np.allclose(margins(p[key]),p[key+'_55'])
        for key in ['mean','0','4','8','direct','joint']:
            assert abs(np.abs(margins(y)-p[key+'_55']).mean()-stats['natural'][key]['mae'][0])<1e-8
        change=hit=0
        for i,r in enumerate(fresh):
            j=r['cycle']
            if i==j:continue
            assert r['frame']==fresh[j]['frame']and r['group']==fresh[j]['group'] and len(pieces(r))==len(pieces(fresh[j]))
            if y[i].argmax()!=alt[i].argmax():
                change+=1
                hit+=int(p['joint'][i].argmax()==y[i].argmax() and p['patched'][i].argmax()==alt[i].argmax())
        assert change==stats['joint']['patch']['shift'] and hit==stats['joint']['patch']['strict']
    path=B/'final.json'
    if '--seal'in sys.argv:
        assert not path.exists() and (B/'README.md').exists()
        for key in ('case','transfer','rescue','prediction','alias','boundary'):
            Image.open(B/(key+'.png')).verify()
        files=sorted([f for f in B.rglob('*')if f.is_file()]+list((ROOT/'tests/gpt5').glob('p4692_*.py')))
        write(path,dict(phase=4692,n=len(files),time=time.strftime('%F %T'),offline=True,
             size=sum(f.stat().st_size for f in files),files={f.relative_to(ROOT).as_posix():sha(f)for f in files}))
    if path.exists():
        doc=read(path)
        for fn,h in doc['files'].items():assert sha(ROOT/fn)==h,fn
        print(doc['n'],doc['size'],sha(path))
if __name__=='__main__':audit()
