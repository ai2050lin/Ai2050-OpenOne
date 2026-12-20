"""Follow-up. Compare role of recipient versus donor for name and part changes."""
from p4511_effects import *
FACT=BASE11/'factor'
RULE=dict(reason='Post hoc, after seeing separate donor and recipient invariance. Test if position of modulation depends on factor. Do not equate confidence with true color.',
    design='For donor contrast B-A, hold residue and swap both donor heads at both recipient parts. Full part by part and name by name square; same-name part primary, also opposite and complete. From 00 to 11 switches, test recipient-first and recipient-last paths, paired with donor-first and donor-last. Mean marginal splits target exactly. Report interaction norm.',
    criterion='Both frames and precisions. On ten centered scores require signed projection lower>.50, R>.50 and gain>=.10 with family lower>0 for both first and last vs competing same order. For identity factor both organs, for part primary include same-register recipients only. Require stable verdict for a whole-factor claim. Secondary product, white, eleven and strata descriptive. BF16 precision anchor. No new independence.')
def factorial(q,y,space,mode,summary,rows,cases):
    a=dict(tensors(y));same=a['both'];swap=a['otherPart']
    for j,fr in enumerate(FRAMES):
        # Cells are 00, 10, 01, 11. For names: taxon then common. For part: flower then fruit.
        squares={}
        for p,part in enumerate(('flower','fruit')):
            z=same[j,:,p]
            squares['name_'+part]=[z[:,:,r,d] for r,d in [(0,0),(1,0),(0,1),(1,1)]]
        cells=[same[j,:,0],swap[j,:,1],swap[j,:,0],same[j,:,1]]
        squares['part_all']=cells
        for h,k in enumerate(('same','alias')):
            squares['part_'+k]=[np.stack([z[:,:,0,h],z[:,:,1,1-h]],2) for z in cells]
        for key,(a0,b0,c0,d0) in squares.items():
            target=d0-a0
            tag='_'.join([mode,fr,space,key]);s=summary[tag]={}
            first=b0-a0;last=d0-c0;mean=(first+last)*.5
            eq(mean+((c0-a0)+(d0-b0))*.5,target)
            dif=last-first
            s['interactionRMS']=energy(dif)/energy(target)
            s['targetRMS']=energy(target);s['relative']=energy(target)/(energy(a0)+energy(d0))*2
            for order,r,u in [('first',first,c0-a0),('last',last,d0-b0),('average',mean,target-mean)]:
                for side,guess,ctrl in [('receiver',r,u),('donor',u,r)]:
                    trial=side+'_'+order
                    v=fit01(q,target,guess,ctrl)
                    eq(score0(target,guess),v['R'][0])
                    v['qualified']=bool(v['signed'][1]>.50 and v['R'][0]>.50 and v['gain'][0]>=.10 and v['gain'][1]>0)
                    s[trial]=v
                    rows.append(dict(panel=tag,side=side,order=order,R=v['R'][0],signed=v['signed'][0],lower=v['signed'][1],
                        gain=v['gain'][0],minGain=v['gain'][1],interaction=s['interactionRMS'],relative=s['relative'],passed=v['qualified']))
            eq(s['receiver_average']['signed'][0]+s['donor_average']['signed'][0],1.)
            if space=='ten':
                for ix,h in enumerate(fam(q)):
                    cases.append(dict(case=tag+'_'+str(ix),family=h,den=norm(target)[ix],receiverError=norm(target-mean)[ix],
                        donorError=norm(mean)[ix],interaction=norm(dif)[ix]))
def evaluate_f(q,log):
    data=np.load(D11/'units.npz');summary={};rows=[];cases=[]
    for j,(mode,panel) in enumerate(data07(D11)):
        for space,y in [('ten',panel['ten']),('eleven',panel['eleven']),('trio',data[mode][...,:3].astype(float)),
                        ('unit9998',data[mode][...,3:].astype(float))]:
            factorial(q,y,space,mode,summary,rows,cases)
        log(mode,j+1,2)
    return summary,cases,rows
if __name__=='__main__':stage11(FACT,evaluate_f,RULE)
