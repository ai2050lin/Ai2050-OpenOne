"""Disambiguate path counters vs catalogue and vs natural winners in guard.json."""
from pathlib import Path
import json,numpy as np
from p4638_base import check_write,L,read,write
def main():
    check_write(L,1<<24)
    g=read(L/'guard.json');scores=np.load(L/'reload1/scores.npy');tape=np.load(L/'update1/path.npz')
    ok=np.array([x['ok'] for x in g['cases']])
    def contr(y):return np.delete(y-y[...,9,None],9,axis=-1)
    for name,arm,start in [('dynamic',1,0),('explicit',4,42)]:
        sl=slice(start,start+42)
        y=contr(tape['start'])
        real=contr(scores[:,arm,[0,4,1,5,2,6,3,7],:11].astype('d'))
        steps=[y,contr(tape['mid'][sl]),tape['pred'][sl],real]
        orig=np.insert(y,9,0,axis=-1).argmax(2)
        for step,z in zip(g['paths'][name],steps):
            v=np.insert(z,9,0,axis=-1).argmax(2)
            ch=v[:,4:]!=orig[:,4:]
            if 'neighbourOffGold' not in step:step['neighbourOffGold']=step['neighbourMoved']
            step['neighbourMoved']=int(ch.any(1).sum())
            step['qualified']=dict(moved=int(ch[ok].any(1).sum()),damaged=int(ch[ok].sum()),maxDriftMedian=float(np.median(abs(z-y)[ok,4:].max((1,2)))))
        assert g['paths'][name][-1]['qualified']['damaged']==g['arms'][name]['ok']['damage'][0]
    write(L/'guard.json',g)
    print(g['paths']['dynamic'])
if __name__=='__main__':main()
