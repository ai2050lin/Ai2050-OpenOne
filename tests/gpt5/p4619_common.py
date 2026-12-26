"""Exploratory paired decomposition on the same biological prompts."""
from p4619_solve import *
def main():
    check_write(N,1<<22)
    y=np.load(verified19('repair1')/'scores.npy').astype(float)
    report={}
    for j,name in enumerate(['joint','two','eleven','double']):
        a,b=center(y[1+2*j:3+2*j]-y[0])
        common=(a+b)/2;difference=(a-b)/2
        assert np.max(abs(a*a+b*b-2*(common**2+difference**2)))<1.e-8
        def pair(sl):
            scores=[]
            for x in [common,difference]:
                ms=np.mean(x[:,sl]**2,axis=(1,2))
                scores.append(np.sqrt(np.maximum(0,ci(ms,test))).tolist())
            return scores
        report[name]=dict(q0=pair(slice(0,4)),q5leaf=pair(slice(4,8)),q6=pair(slice(8,12)),q6leaf=pair(slice(12,16)))
        print(name, np.round([[z[0]for z in a]for a in report[name].values()],3))
    write(N/'common.json',report)
if __name__=='__main__':main()
