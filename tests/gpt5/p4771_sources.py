"""Post-calibration source differences. Observational, actual RMS denominators."""
from p4771_stats import *
def main():
    p=np.load(R/'calib/part0.npz')
    x=p['proj'];den=p['preRMS'][:,None]
    mat=x/den
    assert abs(mat.sum(1)-np.c_[p['gate'],p['up']]).max()<.0001
    assert abs(x[::2,0]-x[1::2,0]).max()<.0001
    # symmetric product difference pooled over paired examples
    dx=(x[::2]-x[1::2])*(1/den[::2]+1/den[1::2])/2
    scale=((1/den[::2]-1/den[1::2])*(x[::2]+x[1::2])/2).sum(1)
    assert abs(dx.sum(1)+scale-(mat[::2]-mat[1::2]).sum(1)).max()<.001
    rs=read(R/'calib_input.json')['rows']
    names=['hs0']+[f'B{i//2}/'+('mlp'if i%2 else 'attn')for i in range(63)]+['rms']
    d=np.concatenate((dx,scale[:,None]),1)
    with (release/'task_sources.csv').open('w',newline='',encoding='utf8')as fp:
        w=csv.writer(fp);w.writerow(['domain','unit','path','source','termMinusTopic','meanAbs'])
        for dom in types:
            ix=np.array([r['domain']==dom for r in rs[::2]])
            for k,(uid,b)in enumerate([(n,j)for j in ['gate','up']for n in G8]):
                a=d[ix,:,k];mean=a.mean(0)
                for label,m,mabs in zip(names,mean,abs(a).mean(0)):w.writerow([dom,uid,b,label,m,mabs])
                if uid==(1978 if dom=='transport'else 11873):
                    print(dom,uid,b,round(float(mean.sum()),4),[(names[t],round(float(mean[t]),3))for t in np.argsort(-abs(mean))[:4]],'norm',round(float(mean[-1]),3))
if __name__=='__main__':main()
