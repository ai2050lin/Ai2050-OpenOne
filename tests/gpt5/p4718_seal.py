from p4718_run import *
if __name__=='__main__':
    check_write(R,5<<30)
    assert groups18()==read(R/'groups.json')and not (R/'seal.json').exists()
    old.verify(p17/'final.json');old.verify(p17/'seal.json')
    for tag in MODELS:assert read(R/f'{tag}.json')==doc18(tag)
    paths=list(R.glob('*.json'))+[R/'protocol.md',p17/'final.json',p17/'seal.json']+[p17/'cross'/k[0]/'frame0.npz'for k in MODELS]+list((ROOT/'tests/gpt5').glob('p4718_*.py'))
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in paths})
    print('sealed',time.strftime('%F %T'))
