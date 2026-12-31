"""Post-hoc: do frozen forecasts resolve the smaller within-prompt changes?"""
from p4785_stats import *
def main():
    z=natural()['z'].astype(float);pr=dict(np.load(R/'prediction.npz'));out=[]
    for kind in ('word','code'):
        x=ix[(cond==0)&((policy>0)==(kind=='code'))]
        pairs=[('competition',x,x+6),('position',x+6,x+12),('demonstrations',x[schedule[x]==0],x[schedule[x]==0]+18),
               ('speaker',x[speaker[x]==0],x[speaker[x]==0]+1)]
        if kind=='code':pairs.append(('mapping',x[policy[x]==1],x[policy[x]==1]+2))
        for name,a,b in pairs:
            assert np.array_equal(slot[a],slot[b])
            for node,c in [('10857',slice(0,1)),('group',slice(0,8)),('other7',slice(1,8)),('control',slice(8,16))]:
                actual=z[a,c]-z[b,c];energy=(actual**2).mean(1);ref=ci(energy,a)[0]
                for key in ('h0','h8','h14','h17'):
                    y=pr[key][a,c]-pr[key][b,c]
                    loss=((y-actual)**2).mean(1);v,l,h=ci(energy-loss,a)
                    out.append(dict(kind=kind,node=node,comparison=name,level=key,n=len(a),frames=frame(a),mseZero=ref,gain=v/ref,delta=v,lo=l,hi=h))
    table('dynamic',out)
if __name__=='__main__':main()
