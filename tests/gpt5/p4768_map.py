"""Native discovery coordinates and held per-unit trajectories. No reselection."""
import p4768_stats as st
st.setup()
from p4768_stats import *
def export():
    tr=np.load(M/'train.npz')
    with (release/'heads.csv').open('w',encoding='utf8',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['block','head','object_contrast','format_contrast','total_norm',*[r+'_'+s for r in ['object','property','format','other']for s in ['norm','mass']]])
        for j,a in enumerate(tr['heads']):
            for h,v in enumerate(a.T):w.writerow([j,h,*v.tolist()])
    with (release/'units.csv').open('w',encoding='utf8',newline='')as fp:
        w=csv.writer(fp)
        w.writerow(['layer','unit','group','obj_contrast','fmt_contrast','mean_abs_write'])
        for j,a in enumerate(tr['groups'],25):
            for h,v in enumerate(a.T):
                name=next((k for k in ['objects','formats','ctrl']if j==29 and h in sel[k]),'')
                w.writerow([j,h,name,*v.tolist()])
    with (release/'held.csv').open('w',encoding='utf8',newline='')as fp:
        w=csv.writer(fp)
        w.writerow(['unit','language','property','style','n','mean_z','neg_count','highest_row','lowest_row',*[a+'_mean_abs_dz'for a in ['objCut','fmtCut','cutBoth','allBack','head14Off']]])
        for m,x in [(29,f['raw']),(31,f['terminal'])]:
            for h,u in enumerate(sel['objects']+sel['formats']+sel['ctrl']if m==29 else d['units']):
                for l in range(3):
                    for k in range(3):
                        for s in [0,1]:
                            i=held[(lang[held]==l)&(task[held]==k)&(style[held]==s)]
                            y=x[i,0,h]
                            w.writerow([f'B{m}/U{u}',LANG[l],attr[k],s,len(i),float(y.mean()),int((y<0).sum()),N+i[y.argmax()],N+i[y.argmin()],
                                 *[float(abs(x[i,ix(a),h]-y).mean())for a in ['objCut','fmtCut','cutBoth','allBack','head14Off']]])
if __name__=='__main__':export()
