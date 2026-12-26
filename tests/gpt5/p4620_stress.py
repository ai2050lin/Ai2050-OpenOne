from p4620_report import *
def main():
    check_write(B,1<<22)
    d=checked('reload1');source=checked('save2')
    rows=read(source/'test.json')
    y=np.load(d/'scores.npy').astype(float)
    assert len(rows)==924
    truth=np.array([r['answer']for r in rows[612:852]])
    ext=y[:,612:852,11:].argmax(-1)
    now=winners(y[:,:612])
    n=winners(y[:,852:876])
    report=[]
    for j,i in enumerate((58,80)):
        z=i-50
        for r in range(2):
            a=1+j*2+r;rep={}
            for q,o,m in [('q8',12*z,now),('q9',12*j,n)]:
                sl=slice(o,o+12)
                pre=m[0,sl];post=m[a,sl]
                teach=[r,r+2];keep=[k for k in range(12)if k not in teach]
                rep[q]=dict(source=pre.tolist(),after=post.tolist(),base=bool((pre[:4]==g[i]).all()),learn=bool((post[teach]==new[i]).all()),harm=count(pre[keep]!=post[keep]))
            protection=now[a]!=now[0];protection=protection.reshape(51,3,4)
            protection[z]=False
            rep.update(pair=i,teach='AB'[r],spill=count(protection),spread=count(protection.any((1,2))),types=protection.sum((0,2)).tolist(),
                       survey=count(ext[a]!=ext[0]),lost=count((ext[0]==truth)&(ext[a]!=truth)),fixed=count((ext[0]!=truth)&(ext[a]==truth)),original=count(ext[0]==truth))
            rep['local']=all(rep[q]['base'] and rep[q]['learn']and rep[q]['harm']==0 for q in ('q8','q9'))
            rep['global']=rep['local']and rep['spill']==0 and rep['survey']==0
            print(i,r,[(rep[q]['base'],rep[q]['learn'],rep[q]['harm'])for q in ('q8','q9')],rep['types'],rep['lost'],rep['fixed'])
            report.append(rep)
    write(B/'stress.json',report)
if __name__=='__main__':main()
