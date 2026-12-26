from p4632_score import *
def main():
    check_write(D,1<<30)
    f=done32('path1')
    m=np.load(f/'moment.npy').astype(float).reshape(2,33,2,-1).mean(2)
    y=np.load(f/'scores.npy')[:,:,:11].astype(float)
    v=np.load(done32('tail1')/'scores.npy')[:,:132,:11].astype(float)
    def err(z):
        a=z-z[-1]
        a=a[:,::2]-a[:,1::2]
        return a.var(-1).reshape(len(z),33,2).mean(2)
    t0=err(v);t1=err(y)
    assert abs(v[-1]-y[-1]).max()<.002
    out={}
    for i,u in enumerate(m):
        a,b,c,d=u[:,:4].T
        z=dict(C=interval(a-b,a),D=interval(c-d,c),tail=interval(t1[i],np.ones(33),root=True),vs_first=interval(t0[6]-t1[i],t0[6]),vs_local=interval(t0[8]-t1[i],t0[8]),vs_erase=interval(t0[5]-t1[i],t0[5]),sources={})
        for j,k in enumerate(src):
            energy,pr,ab=u[:,4+3*j:7+3*j].T
            z['sources'][k]=dict(projection=interval(pr,a),energy=interval(energy,a),remove=interval(ab-b,a))
        out[str(i)]=z
        print(i,z['C'],z['D'],z['tail'],z['vs_erase'])
        print([(k,round(l['projection'][0],4),round(l['remove'][0],4))for k,l in z['sources'].items()])
    write(D/'integral.json',out)
if __name__=='__main__':main()
