from p4715_panel import *
if __name__=='__main__':
    check_write(R,5<<30)
    kind=sys.argv[1];assert kind in ('cal','cross')
    target=R/(kind+'_seal.json')
    assert not target.exists()
    ss=P/'p4697/snapshots.json'
    if kind=='cal':
        for a in (p14/'final.json',ss):
            old.verify(a);print('verified',a,len(read(a)),flush=True)
    else:old.verify(R/'cal_seal.json')
    gs=groups15();assert gs==read(R/'groups.json')
    for tag in MODELS:assert panel15(tag,gs)==read(R/f'{tag}.json')
    files=[ss,p14/'final.json',*R.glob('*.md'),*R.glob('*.json')]+[ROOT/'tests/gpt5'/name for name in ['p4715_panel.py','p4715_cal.py','p4715_seal.py','p4714_panel.py','p4713_run.py','p4712_run.py','p4692_run.py','p4686_run.py','p4668_run.py','p4612_base.py','p4609_stream.py','research_models.py']]
    if kind=='cross':files.extend([ROOT/'tests/gpt5'/f'p4715_{a}.py'for a in ('cross','predict')])
    write(target,{str(k.relative_to(ROOT)):sha(k)for k in files})
    print('ready',time.strftime('%F %T'))
