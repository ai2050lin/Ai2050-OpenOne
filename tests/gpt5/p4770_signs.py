"""Exploratory readout on fixed city/country columns even when labels change."""
import p4770_stats as st
st.setup()
from p4770_stats import *
def measure(g,u,b,raw,j,i):
    delta=raw[:,:,0]-raw[:,:,1]
    gain=delta[i,0]-delta[i,j('u11873')]
    x=dict(gate=g[i,6],up=u[i,6],z=b[i,0],fixedDrop=gain,
           fixedBefore=delta[i,0],choiceChange=delta[i,j('choice')]-delta[i,0],
           choiceDz=b[i,j('choice')]-b[i,0],nameDz=b[i,j('name')]-b[i,0])
    return dict(n=len(i),**{k:dict(mean=float(v.mean()),negative=int((v<0).sum()),absMean=float(abs(v).mean()))for k,v in x.items()})
def main():
    main={};cross={}
    for key,mask in groups.items():
        for c in [0,1,'all']:
            i=ids[mask&keep&((cls==c)if c!='all'else True)]
            main[f'{key}.{c}']=measure(a['gate'],a['up'],z[:,:,at[6]],y,ix,i)
    rs=read(R/'cross_input.json')['rows']
    l=[np.load(R/f'cross/part{k}.npz')for k in (0,512)]
    j=read(R/'cross/arms.json').index
    def get(k):return np.concatenate([p[k]for p in l],axis=int(k=='branchZ'))
    h=l[0]['units'].tolist().index(11873)
    for c in [0,1]:
        for u in [0,1]:
            for v in [0,1]:
                i=np.array([b for b,x in enumerate(rs)if (x['category'],x['u'],x['v'])==(c,u,v)])
                cross['.'.join(map(str,[c,u,v]))]=measure(get('gate'),get('up'),get('branchZ')[:,:,h].T,get('option'),j,i)
    write(release/'signs.json',dict(exploratory=True,unit=11873,main=main,cross=cross,columns=[' city',' country']))
if __name__=='__main__':main()
