from p4719b_run import *
if __name__=='__main__':
    check_write(R,3<<30);assert not (R/'seal.json').exists()
    old.verify(first/'seal.json')
    for k in MODELS:assert doc19(k,material())==read(R/f'{k}.json')
    files=list(R.glob('*.json'))+[R/'protocol.md',first/'seal.json',first/'pairs.json']+list((ROOT/'tests/gpt5').glob('p4719b_*.py'))+[first/f'{k}.json' for k in MODELS]
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    print('sealed',time.strftime('%F %T'))
