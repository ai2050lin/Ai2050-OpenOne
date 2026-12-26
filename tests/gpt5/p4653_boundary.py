"""All competing colours at every saved dose. Crossing refers only to a sampled grid point."""
from p4653_evaluate import *
def run(tag):
    check_write(B,10<<20)
    p=B/(tag[0]+'3')
    ready(p)
    q=read(B/'qualification.json');a=q['dirs']
    rows=[]
    seq=np.load(p/'effects.npz')['y'].transpose(1,0,2,3).astype(float)
    cal=np.load(p/'cal.npz');doses=cal['doses'];steps=cal['pick']
    selector=np.array([[o[k]for k in 'abc']for o in a])
    base=np.load(root(tag)/'y.npy')[:-2].reshape(-1,6,11)[selector].reshape(len(a),18,11)
    orig=base.argmax(-1)
    trajectory=np.concatenate([base[:,None],seq],1)
    m=np.arange(11)[None,None,None,:]==orig[:,None,:,None]
    boundary=(trajectory*m).sum(-1)-np.where(m,-np.inf,trajectory).max(-1)
    blue=trajectory[:,:,:,1]-np.delete(trajectory,1,-1).max(-1)
    j=np.arange(len(a))
    cross=boundary[:,1:]<0
    first=np.where(cross.any(1),1+cross.argmax(1),0)
    winner=trajectory.argmax(-1)
    cause=winner[j[:,None],first,np.arange(18)]
    third=(cause!=1)&(first>0)
    arms={}
    strictly=np.array([o['strict']for o in a])
    for i,o in enumerate(a):
        for k in range(18):
            item=q['items'][o['abc'[k//6]]]
            rows.append(dict(index=i,item=item['names'][0],slot='ABC'[k//6],name=item['names'][k%6//2],frame=k%2,base=colors[orig[i,k]],lead0=boundary[i,0,k],firstDose=doses[first[i,k]-1] if first[i,k]else '',newWinner=colors[cause[i,k]] if first[i,k]else '',selectedDose=doses[steps[i]],selectedWinner=colors[winner[i,1+steps[i],k]],**{'margin'+str(j0):x for j0,x in enumerate(boundary[i,:,k])}))
    for n,slots in dict(english=[0],rewrite=[1],zh=[2,3],es=[4,5],pair=range(6,12),third=range(12,18)).items():
        ix=np.array(list(slots));g=first[:,ix]
        active=g>0
        selected=winner[j,steps+1][:,ix]
        arms[n]=dict(count=g.size,cross=int(active.sum()),nonBlue=int(third[:,ix].sum()),returnToOld=int((active&(winner[:,-1,ix]==orig[:,ix])).sum()),changedAtPick=int((selected!=orig[:,ix]).sum()),blueAtPick=int((selected==1).sum()))
    # Does ANY measured dose achieve full transfer and protect the controls even under an oracle?
    wins=(winner[:,1:,:6]==1).all(2)
    clean=(winner[:,1:,6:]==orig[:,None,6:]).all(2)
    anything=(wins&clean).any(1)&strictly
    origonly=(winner[:,1:,0]==1)&clean
    out=dict(roles=arms,anySix=int((wins.any(1)&strictly).sum()),anySafeSix=int(anything.sum()),anySafePair=int((anything&anything[j^1]).sum()//2),
             anyEnglishProtected=int((origonly.any(1)&strictly).sum()),anyEnglish=int(((winner[:,1:,0]==1).any(1)&strictly).sum()),strictCount=int(strictly.sum()))
    write(B/(tag+'_boundary.json'),out)
    csvfile(tag+'_boundary.csv',rows)
    print(tag,out)
if __name__=='__main__':run(sys.argv[1])
