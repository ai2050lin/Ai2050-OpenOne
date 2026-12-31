"""Keep calibration separate from primary result. Run as a separate process."""
import p4769_stats as st
from p4769_panel import *
def main():
    st.M=R/'calib';st.rr=read(R/'calib_input.json')['rows']
    st.obj,st.order,st.far,st.active,inv=[np.array([r[k]for r in st.rr])for k in ['obj','order','far','active','inv']]
    st.setup();assert not read(st.M/'audit.json')['bad']
    db={}
    i,j=[np.flatnonzero((inv==v)&(st.active==0))for v in (0,1)]
    for h,label in [(i,'aligned'),(j,'reversed')]:
        a=db[label]=st.effect(h)
        a['stages']=st.stages(h+1)
        a['bothCorrect']=int((st.cat[h,0]&st.num[h+1]&st.cat[h+1,3]).sum())
        a['bothReverse']=int((st.cat[h+1,0]&st.num[h]&st.cat[h,3]).sum())
        a['cross']={str(o)+str(k):st.effect(h[(st.order[h]==o)&(st.far[h]==k)])for o in range(2)for k in range(2)}
        print(label,a['numbered'],a['direct'],a['both'],a['correctAfterNumber'],a['bothCorrect'],a['bothReverse'])
        print('D',np.round(a['margin']['clean'],4),'list',np.round(a['listRole'],4),'vsPeer',np.round(a['vsPeer'],4))
        print('content',np.round(a['stages'][3]['drop']['off3'],4),'rescue',np.round(a['stages'][3]['restore'],4))
    for col,x in [('m',st.f['m'][:,0,0]),('number',st.num.astype(float)),('listLoss',st.f['m'][:,0,0]-st.f['m'][:,0,st.ix('list')])]:
        a=np.zeros(len(x));a[i]=(x[i+1]-x[i])-(x[j+1]-x[j])
        db[col]=st.ci(a,i);print(col,db[col])
    write(R/'calib_stats.json',db)
if __name__=='__main__':main()
