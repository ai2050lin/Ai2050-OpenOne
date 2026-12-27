"""Post hoc error attribution with access to real outcomes. Never a forecast."""
import p4696_stats as stats
from p4696_stats import *
def main():
    check_write(B,2<<20)
    result={}
    for tag in ['qwen','glm','llama']:
        stats.B=B/'aligned' if tag=='llama' else B
        doc,z,p=load(tag)
        i,j=np.array(doc['edges']).T
        y=center(z['base'])
        u=center(z['dynamic'])
        low=gap(y[j])<=1
        interaction=split(u)
        actualAdd=u-interaction
        assert np.max(abs(contrast(actualAdd,cells(len(y)//4))))<1e-9
        assert np.allclose(p['add']+p['interaction'],p['joint'])
        result[tag]={}
        for source,a,b in [('predicted',p['natural'][i],p['donor']),('observed',y[i],y[j])]:
            for key,v in [('joint',p['joint']),('actualI',p['add']+interaction),('actualAdd',actualAdd+p['interaction']),('actualBoth',u)]:
                data=assessment(y[i],y[j],u,a,b,v,low)
                data['mae']=ci(error(u,v)[low],i[low]//8)
                result[tag][source+'_'+key]=data
                print(tag,source,key,*[data[n]for n in ['strict','thirdTP','thirdFP','thirdExact']],round(data['mae'][0],3))
        assert result[tag]['observed_actualBoth']['thirdExact']==result[tag]['observed_actualBoth']['third']
        # Compare a single margin in the first quartet to the aggregate criterion.
        v=z['doseAB'][0].astype(float)
        h=v[:,:,2]-v[:,:,4]
        F=h[0]-h[1]
        J=(F[6]-F[4])*8
        H=(F[6]+F[4]-2*F[5])*256
        result[tag]['example']=dict(raw=h.tolist(),F=F.tolist(),slope=J,curvature=H,quarter=F[8]-F[5],
            predicted=J/4+H/32,edges=(z['dynamic'][[1,2,4,5]][:,[2,4]]).tolist())
    write(B/'diagnostic.json',result)
if __name__=='__main__':main()
