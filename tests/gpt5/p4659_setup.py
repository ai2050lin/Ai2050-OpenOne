from p4659_base import *
if __name__=='__main__':
    assert not (B/'seal.json').exists()
    seal=read(B/'upstream.json')
    files=[B/'protocol.md',B/'upstream.json',Path(__file__),code/'p4659_switch.py']
    for tag in tags:
        prev=O58/(tag[0]+'1')
        for k,h in read(prev/'done.json').items():
            assert sha(prev/k)==h
            files.append(prev/k)
        files.append(O58/(tag+'.json'))
    for f in files:seal[str(f.relative_to(ROOT))]=sha(f)
    write(B/'seal.json',seal)
