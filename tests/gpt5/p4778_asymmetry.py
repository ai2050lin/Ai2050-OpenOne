"""Post hoc audit of which actual answer tokens benefited. Never a new confirmation set."""
from p4778_stats import *
import p4778_stats as d
def main():
    d.load_data();items=[]
    b=j('both');z=j('bothGU')
    for tag in ('new','old'):
        for h,name in enumerate(names2):
            ix=a[(panel==tag)&(mode==h)]
            for col in np.unique(idx[ix]):
                for t0 in [0,1,2]:
                    i=ix[(idx[ix]==col)&((topic[ix]==t0)|(t0==2))]
                    saved=i[~d.hit[i,b]&d.hit[i,z]];lost=i[d.hit[i,b]&~d.hit[i,z]]
                    gain=ci(d.err[:,b]-d.err[:,z],i)
                    items.append(dict(panel=tag,form=name,code=words[col],topic=str(t0)if t0!=2 else 'all',count=len(i),
                        clean=int(d.hit[i,0].sum()),blocked=int(d.hit[i,b].sum()),rescued=int(d.hit[i,z].sum()),
                        beforeZ=float(d.Z[i,0].mean()),damageZ=float(d.Z[i,b].mean()),
                        beforeU=float(d.U[i,0].mean()),damageU=float(d.U[i,b].mean()),gain=gain[0],low=gain[1],high=gain[2],
                        saved=saved.tolist(),lost=lost.tolist()))
    with (release/'by_token.csv').open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    print([(x['code'],x['form'],x['rescued']-x['blocked'],round(x['gain'],4))for x in items if x['topic']=='all'])
if __name__=='__main__':main()
