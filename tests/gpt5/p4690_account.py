"""Source-of-error diagnostics on the old and new queries, never used to tune models."""
from p4690_objects import *
def account(tag):
    pred,cat,y,ref,z=predictions(tag)
    detail={}
    for f in [1,2]:
        x=y[:,0];true_change=y[:,f]-x
        detail[f]={}
        for key,estimate in pred[14].items():
            initial,change=estimate[:,0],estimate[:,f]
            correct=(x.argmax(-1)==initial.argmax(-1))
            delta=estimate[:,0]-x
            eps=change-true_change
            parts=[mse(delta),mse(eps),2*(delta*eps).mean((1,2))]
            assert np.allclose(sum(parts),mse(initial+change-y[:,f]))
            report=dict(startError=parts[0].mean(),changeError=parts[1].mean(),
                        cross=parts[2].mean(),endError=sum(parts).mean(),
                        ifIncrementKnown=flips(x,y[:,f],initial,initial+true_change),
                        correctStart=flips(x[correct],y[:,f][correct],initial[correct],(initial+change)[correct]))
            if key=='joint':
                # Quadratic score advantage over simple reference retrieval by group.
                report['groupGain']=ci(mse(pred[14]['direct'][:,f]-true_change)-parts[1],labels)
                report['whenCategoryCorrect']=flips(x[cat['14']==1],y[cat['14']==1,f],
                                              initial[cat['14']==1],(initial+change)[cat['14']==1])
                print(tag,f,'MSE',np.round([v.mean()for v in parts],3),
                      'trueChangeStrict',report['ifIncrementKnown']['strict'],
                      'whenClassKnown',report['whenCategoryCorrect']['strict'],report['whenCategoryCorrect']['shift'])
            detail[f][key]=report
    write(B/f'{tag}_account.json',detail)
if __name__=='__main__':
    for tag in sys.argv[1:]or models:account(tag)
