"""P4559. Cross-name, opposite owner controls with fixed recipient attention and equal dose."""
from p4559_values import *
def run(d,store):
    pairs=pairs59();ij=np.array([p['ids']for p in pairs])
    data=field('values');s=data['score']
    x=center(s[...,:11].astype(float))
    z=center(p58.field('joint')['score'][ij,...,:11].astype(float))
    dose=data['dose'].astype(float).reshape(16,len(ij),2,2,2,6,4).sum((0,2,3,4))
    require(np.allclose(dose[:,:,0],dose[:,:1,0],rtol=1e-5),'matched')
    rows=[];doseRows=[]
    for label,mask in [('all',np.ones(len(pairs),bool)),('plain',[p['plain']for p in pairs])]:
        for g,i,agg in split(pairs,mask):
            for j,k in enumerate(ARMS[2:]):
                a,b,c,u=dose[i,j].T
                doseRows.append(add(dict(**g,sample=label,arm=k),agg,dict(size=a),dict(retained=(a,u),G=(c-b,c),relative=(a,c))))
            for form,sl in FORMS:
                if label=='plain' and form!='both':continue
                for metric in ['contrast','mean']:
                    h=x[:,0]-x[:,1] if metric=='contrast' else x.mean(1)
                    v=z[:,0]-z[:,1] if metric=='contrast' else z.mean(1)
                    for key,target in [('exact',h[:,:,:,1]),('R',v[:,:,:,9]),('F',v[:,:,:,0])]:
                        e=sq(h-target[:,:,:,None])[i,:,sl].mean((1,2)).T
                        for j,k in enumerate(ARMS):
                            rows.append(add(dict(**g,form=form,sample=label,metric=metric,target=key,arm=k),agg,dict(error=e[j]),
                                dict(G=(e[0]-e[j],e[0]),keyAdv=(e[7]-e[6],e[0]),vsSlot=(e[4]-e[6],e[0]),vsUniform=(e[2]-e[6],e[0]),
                                    slotAdv=(e[5]-e[4],e[0]),uniformAdv=(e[3]-e[2],e[0]))))
    check41(d,'results.csv',rows,store);check41(d,'dose.csv',doseRows,store)
    pack(d,'data.npz',dict(dose=dose,top=classify(s[...,:11]),ij=ij),store)
if __name__=='__main__':
    calc(protocol('valuecheck',dict(SPEC,method='values protocol. Same owner vs other, G centered squared contrast and shared mean, paired family advantage. Plain sensitivity. Exact teacher, R and F separate.'),['valuecheck','values'],['values']),run)
