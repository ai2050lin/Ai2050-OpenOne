"""Post hoc: the same scene and assignment must be solved in both directions and both main formats."""
from p4776_stats import *
import p4776_stats as st
def main():
    st.setup()
    base=a[(mode=='letter')&(pos==0)]
    both=base[st.ok[base[:,None]+np.arange(4),0].all(1)]
    out={}
    for f,i in [('letter',both),('role',both+2)]:
        h=np.sort(np.r_[i,i+1])
        def means(name):
            k=st.j(name)
            return dict(hit=int(st.ok[h,k].sum()),error=float(st.err[h,k].mean()),gap=float(st.m[h,k].mean()))
        z={key:means(key)for key in ['clean','other','otherPos','otherRole','otherLabel','otherAnswer','state14','state14Other','state14Wrong','state14Peer','state14HM','offH','peerH']}
        out[f]=dict(n=len(h),sets=len(np.unique(slot[h])),groupCount=len(np.unique(group[h])),rows=(h+384).tolist(),arms=z)
        print(f,len(h),out[f]['sets'],out[f]['groupCount'],[x['hit']for x in z.values()],[round(x['error'],2)for x in z.values()])
    write(release/'overlap.json',out)
if __name__=='__main__':main()
