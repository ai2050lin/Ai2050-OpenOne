"""End-to-end reproducibility check for P4585 and explicit guard failure recovery."""
from p4585_verify import *
def verify():
    failed=R85/'step2/local'
    ix=jsonread(failed/'index.json')
    need(ix['state']=='failed' and not (failed/'scores.npz').exists(),'step2')
    check(failed/'projected.npz',jsonread(failed/'seal.json')['file'])
    check(failed.parent/'offline_plan.json',ix['plan'])
    for k in ['rate','pred','coeff']:
        need(np.array_equal(np.load(failed/'projected.npz')[k],np.load(R85/'step3/local/projected.npz')[k]),'guard recovery')
    doc=jsonread(MAT);need(len(doc['selected'])==len(set(z[0]['family']for z in doc['examples']))==26,'family')
    with (R85/'interference.csv').open(encoding='utf8',newline='')as f:need(len(list(csv.DictReader(f)))==3120,'export')
    with (R85/'edits.csv').open(encoding='utf8',newline='')as f:need(len(list(csv.DictReader(f)))==208,'lora export')
    need(all(jsonread(R85/'single.json')[name]['pass'] for name in ARMS),'diagnostics')
    audit(False)
if __name__=='__main__':
    verify()
    if sys.argv[-1]=='finish':finish()
