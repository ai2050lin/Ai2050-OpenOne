"""Exploratory controls after the discovery and country batches. No change to primary gates."""
from p4775_stats import *
import p4775_stats as st
def ciN(x,i):
    sl,g=np.unique(slot[i],return_inverse=True);n=len(sl)
    t=np.bincount(g,weights=x[i])/np.bincount(g)
    p=np.random.default_rng(4775).multinomial(n,[1/n]*n,4000)/n
    return [float(t.mean()),*np.percentile(p@t,[2.5,97.5]).tolist()]
def main():
    st.setup();m=st.m;j=st.j;b=st.buff
    length=np.array([v.count(2)for v in d['reg'][first:]])
    eq=length==length[a//48*48+(a%48+24)%48]
    out={}
    for f in ['country','rock']:
        part=out[f]={}
        for form in modes:
            i=a[(family==f)&(mode==form)];sub=part[form]={}
            inner=(st.W[:,j('state')]==st.W[a^1,0]);can=st.W[:,0]!=st.W[a^1,0]
            sub['separable']=int(can[i].sum())
            sub['stateFollowsOpposite']=int((inner[i]&can[i]).sum())
            sub['cacheFollowsOpposite']=int(((st.W[i,j('cache')]==st.W[i^1,0])&can[i]).sum())
            for l in ['21','28']:
                u=sub[l]={}
                for k,idc in [('all',i),('aligned',i[eq[i]]),('unequal',i[~eq[i]])]:
                    z=u[k]=dict(n=len(idc),slots=len(set(slot[idc])))
                    for op in ['q','k','v','kv','qkv','suffix','qSuffix','sceneOff','cut','peer']:
                        z[op]=ciN(m[:,0]-m[:,j(l+op)],idc)
                    z['brokenMinusCoherent']=ciN(m[:,j(l+'kv')]-.5*(m[:,j(l+'k')]+m[:,j(l+'v')]),idc)
            # Natural direct contributions, at the actual final RMS scale. Context effect includes position and template interactions.
            t=b['trace'];im=i[music[i]]
            sub['projection']={}
            for x,y in [(0,7),(8,13),(14,20),(21,21),(22,27),(28,28),(29,31)]:
                z=sub['projection'][str(x)+'-'+str(y)]={}
                for component,a0 in [('att',1),('mlp',2)]:
                    z[component]=(t[im,x*2+a0:y*2+a0+1:2]-t[im^1,x*2+a0:y*2+a0+1:2]).sum(1).mean(0).tolist()
            sub['projection']['embedding']=(t[im,0]-t[im^1,0]).mean(0).tolist()
    write(release/'controls.json',out)
if __name__=='__main__':main()
