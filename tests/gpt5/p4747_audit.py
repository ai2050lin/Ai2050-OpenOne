"""Review a frozen local P4747 packet. Optional snapshot rehash is I/O-heavy."""
from p4747_panel import *
def audit():
    checked={}
    def check(path):
        for key,val in read(path).items():
            if key in checked:assert checked[key]==val
            else:
                assert sha(ROOT/key)==val,key
                checked[key]=val
    if '--sources'in sys.argv:check(R/'verified.json')
    check(R/'seal.json')
    assert len(read(R/'verified.json'))==226
    for tag in MODELS:
        d=R/tag
        pred=read(d/'prediction.json')
        plan=read(d/'plan.json')
        assert pred['when']<plan['when'] and plan['seal']==sha(R/'seal.json')
        assert max(read(R/f'{tag}_verify.json').values())<.01
        assert read(R/f'{tag}.json')['model']==describe(tag)
        assert (d/'pred.npy').stat().st_size>0
        assert len(read(R/f'{tag}.json')['rows'])==3328
        assert len(read(R/f'{tag}_chain.json')['passed'])==4
        print(tag,plan['when'],pred['when'],flush=True)
    manifest=read(R/'final.json')
    for key,h in manifest['sha256'].items():
        if key in checked:assert checked[key]==h
        else:assert sha(ROOT/key)==h,key
    assert manifest['run']==read(R/'conclusion.json')['run']
    assert sum(1 for _ in (R/'case_results.jsonl').open(encoding='utf8'))==19200
    print(manifest['run'],len(manifest['sha256']),'local files verified')
if __name__=='__main__':audit()
