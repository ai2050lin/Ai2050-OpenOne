from p4728_forecast import *
check_write(R,10<<30)
assert not (R/'seal.json').exists()
assert read(R/'verified.json')=={**read(P/'p4697/snapshots.json'),**read(prev27/'final.json')}
gs=selection();assert gs==read(R/'groups.json')
for tag in MODELS:
    assert panel28(tag,gs)==read(R/f'{tag}.json')
    y=targets(tag)
    assert y['H'].shape==(250,2,2,2,4,4)
    assert all(np.isfinite(x).all()for x in y.values())
    np.save(R/f'{tag}_fixed.npy',fixed(tag))
    print(tag,y['roles'].mean((0,1)))
src=R.parent.parent
lst=[case,*R.glob('*.json'),*R.glob('*.npy'),R/'protocol.md',*src.glob('p4728*.py')]
lst.extend(ROOT/f for f in read(prev27/'seal.json')if f.endswith('.py'))
write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in lst})
print('sealed',len(lst),time.strftime('%F %T'))
