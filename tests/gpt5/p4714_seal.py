from p4714_panel import *
if __name__=='__main__':
    check_write(R,6<<30)
    assert not (R/'seal.json').exists()
    s0=P/'p4697/snapshots.json'
    for f in (p13/'final.json',s0):
        old.verify(f);print('verified',f,len(read(f)),flush=True)
    gs=newgroups()
    assert gs==read(R/'groups.json')
    for tag in MODELS:
        assert panel14(tag,gs)==read(R/f'{tag}.json')
    files=[p13/'final.json',s0,*R.glob('*.json'),R/'protocol.md']+[ROOT/'tests/gpt5'/f for f in ['p4714_seal.py','p4714_panel.py','p4714_predict.py','p4714_run.py','p4713_panel.py','p4713_run.py','p4713_metric.py','p4693_run.py','p4712_predict.py','p4712_run.py','p4712_panel.py','p4709_predict.py','p4703_run.py','p4692_run.py','research_models.py']]
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    print('ready',time.strftime('%F %T'))
