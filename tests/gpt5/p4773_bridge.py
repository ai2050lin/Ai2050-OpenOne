"""Natural signed calculation, no additional model tests. Separate numerator and normalization."""
import p4773_stats as st
st.setup()
from p4773_stats import *
def explain():
    direct=files[0]['direct'];result={}
    for name in ['country_copy','country_retrieve','country_continue','country_uncued','city_copy','city_retrieve','replay','replayCopy','replayTopic']:
        if name.startswith('replay'):
            i=idx[task=='replay']
            if name!='replay':i=i[(ans[i]=='country')==(name=='replayCopy')]
        else:
            y,k=name.split('_');i=idx[(task==k)&(target==y)]
        q=result[name]={}
        rm=a['rms'][i,0];q['count']=len(i)
        natural=a['z'][0,i];damaged=a['z'][6,i]
        fac=(direct[0]-direct[[voc.index(rr[t]['right'])for t in i]])/rm[:,None]
        diff=(natural-damaged)*fac
        motion=(a['motion'][0,i]-a['motion'][1,i])[:,:,-1]/rm[:,None]
        term=m[i,6]*(a['rms'][i,6]/rm-1)
        assert abs(motion.sum(1)+term-d[i,6]).max()<.001
        blocks=dict(att23=motion[:,0],mlp23_29=motion[:,1:14:2].sum(1),att24_29=motion[:,2:14:2].sum(1),
                    att30=motion[:,14],mlp30=motion[:,15],att31=motion[:,16],old9=diff[:,:9].sum(1),
                    new16=diff[:,9:25].sum(1),other31=motion[:,17]-diff[:,:25].sum(1),rms=term)
        q['blocks']={k:[float(v.mean()),float(abs(v).mean())]for k,v in blocks.items()}
        q['units']={str(u):[float(np.mean(v)),float(np.mean(abs(v)))]for u,v in zip(L['units'],diff.T)}
        q['projections']={}
        for b,h in [(23,13),(30,12)]:
            parts=a['p'+str(b)][i,h]/a['preRMS'][i,:,None]
            q['projections'][str(b)]=dict(mean=parts.mean(0).tolist(),absMean=abs(parts).mean(0).tolist())
        q['zBothNegative']=(natural[:,:2]<0).all(1).sum().item()
        q['sensitivity']={}
        for b in ['h23','h30','joint','repair30','repair30ctl','restore30all','restore31att']:
            change=abs(z[j(b),i]-z[0,i])
            q['sensitivity'][b]=change.mean(0).tolist()
        if name in ['country_copy','country_continue','replay','replayCopy']:
            print(name,'negative',q['zBothNegative'],'absolute change',np.round(q['sensitivity']['joint'],4),
                'top',sorted(q['units'].items(),key=lambda p:-p[1][1])[:3])
            print('mean contributions',np.round([v[0]for v in q['blocks'].values()],4))
    write(release/'bridge.json',result)
if __name__=='__main__':explain()
