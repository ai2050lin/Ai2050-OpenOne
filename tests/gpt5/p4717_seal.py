from p4717_panel import *
if __name__=='__main__':
    check_write(R,5<<30)
    assert not (R/'seal.json').exists()
    gs=groups17()
    assert gs==read(R/'groups.json')
    for tag in MODELS:assert panel17(tag,gs)==read(R/f'{tag}.json')
    files=[*R.glob('*.json'),R/'protocol.md',p16/'final.json',p15/'final.json',P/'p4697/snapshots.json',*[(p16/'cross'/k[0]/(z+'.npz'))for k in MODELS for z in ('test0','train')]]
    old.verify(p16/'final.json')
    files+=[ROOT/'tests/gpt5'/(f+'.py') for f in ['p4717_run','p4717_panel','p4717_predict','p4717_seal','p4716_panel','p4715_panel','p4715_cross','p4715_predict','p4713_run','p4712_run','p4692_run','p4686_retry','p4709_predict','p4668_run','p4612_base','p4609_stream','research_models']]
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    print('sealed',time.strftime('%F %T'))
