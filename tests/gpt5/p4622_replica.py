from p4622_score import *
def main():
    check_write(U,1<<22)
    a=np.load(valid('cross1')/'cross.npz');idx=a['ids'];b=a['base'][idx]
    key=idx.copy();key[:,12:]=np.arange(12)%4
    report={};c=[]
    for i in range(2):
        one,out=record(a['score'][i],b,key)
        white=g[test]==9
        one['white']=dict(n=count(white),learn=count(out['learn'][white]),ext=count(out['ext'][white]),total=count(out['passed'][white]),both=count(out['passed'][white].all(1)))
        one['correctExt']=count(out['clean'][:,0,12:]==9)
        report[['base','protected'][i]]=one;c.append(out)
    for subset,sel in [('all',np.ones(51,bool)),('white',white)]:
        report[subset]={}
        for k in ['learn','ext']:
            v=(c[1][k]*1.-c[0][k]).reshape(51,-1).mean(1)
            report[subset][k]=ci(v[sel],test[sel])
    prev=np.load(U/'results.npz')
    for m,tag in enumerate(['base','protected']):
        report[tag]['across']=test[(prev[tag+'_passed']&c[m]['passed']).all(1)].tolist()
        report[tag]['acrossLocal']=test[(prev[tag+'_local']&c[m]['local']).all(1)].tolist()
    print(report)
    write(U/'repeat.json',report)
if __name__=='__main__':main()
