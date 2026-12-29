from p4719_run import *
if __name__=='__main__':
    check_write(R,5<<30)
    assert not (R/'seal.json').exists()
    g=material();assert g==read(R/'pairs.json')
    for tag in MODELS:assert doc19(tag,g)==read(R/f'{tag}.json')
    paths=list(R.glob('*.json'))+[R/'protocol.md',p18/'final.json',p18/'seal.json',P/'p4464/source/plants.csv',ROOT/'tests/gpt5/p4689_panel.py']+list((ROOT/'tests/gpt5').glob('p4719_*.py'))
    for tag in MODELS:
        paths.extend([p18/'cross'/tag[0]/n for n in ('forecast.npz','test.npz')]+[p17/'cross'/tag[0]/'frame0.npz'])
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in paths})
    print('sealed',time.strftime('%F %T'))
