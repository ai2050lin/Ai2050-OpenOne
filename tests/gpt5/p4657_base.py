from p4656_panel import *
O56=B
B=P/'p4657'
vg=P/'within_class_color_v1/questions.jsonl'
plants=P/'p4623/pool.json'
def verify():
    check_write(B,12<<30)
    assert not (B/'upstream.json').exists()
    m=O56/'final.json'
    assert sha(m)=='2cd170c56ad96cc25614a0fe32a840b3fd8a2f6463060d229037d05f82843b06'
    for k,h in read(m)['files'].items():assert sha(ROOT/k)==h,k
    assert sha(vg)=='f925a60089c5d510f641dd3f811ad62902a2bc22dbe0d4f0568128132e7bc290'
    assert sha(plants)==read(P/'p4623/seal.json')[str(plants.relative_to(ROOT))]
    up=read(O56/'seal.json')
    for k,h in up.items():
        print(time.strftime('%T'),k,flush=True);assert sha(ROOT/k)==h,k
    for f in (vg,plants,m,Path(__file__)):up[str(f.relative_to(ROOT))]=sha(f)
    write(B/'upstream.json',up)
if __name__=='__main__':verify()
