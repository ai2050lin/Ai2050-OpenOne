from p4720_run import *
if __name__=='__main__':
    check_write(R,7<<30);assert not (R/'seal.json').exists()
    p,e=roster();assert read(R/'roster.json')==dict(plants=p,edges=e,receivers=receivers())
    files=list(R.glob('*.json'))+sources+[R/'protocol.md',first/'final.json',P/'p4697/snapshots.json']
    old.verify(files[-1]);old.verify(first/'final.json')
    for tag in MODELS:
        assert document(tag,p)==read(R/f'{tag}.json')
        files.extend([p18/'cross'/tag[0]/'test.npz',first/'cross'/tag[0]/'test.npz'])
    files+=list((ROOT/'tests/gpt5').glob('p4720*.py'))+[ROOT/'tests/gpt5'/f for f in ('p4715_cross.py','p4715_predict.py','p4719_run.py','p4712_run.py','research_models.py','p4719b_panel.py')]
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    print('sealed',time.strftime('%F %T'))
