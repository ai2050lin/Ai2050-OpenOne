"""Build the standalone local atlas. No client or network dependencies."""
from p4627_base import *
def main():
    check_write(U,1<<26)
    d=read(U/'design.json')
    atlas=read(U/'atlas.json')
    b=U/'test2'
    y=np.load(b/'y.npy').reshape(22,24,2,2,3,2,13).transpose(1,2,3,4,0,5,6)
    pairs=d['pairs'][16:40]
    cases=[]
    for v,z in zip(pairs,y):
        cases.append(dict(group=v['group'],names=[o['names']for o in v['objects']],truth=[o['truth'][0]for o in v['objects']],scores=np.round(z.astype(float),5).tolist()))
    output=dict(atlas=atlas,causal=read(U/'test2-effects.json'),cases=cases,source=read(b/'audit.json'),extra=read(U/'matched.json'),label=read(U/'label1/audit.json')['results'])
    template=Path(__file__).with_suffix('.html').read_text('utf8')
    assert template.count('__FIELD__')==1
    (U/'atlas.html').write_text(template.replace('__FIELD__',json.dumps(output,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')),'utf8')
if __name__=='__main__':main()
