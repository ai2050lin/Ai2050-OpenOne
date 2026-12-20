"""P4514 endpoint window. Transfer the direction of a species difference, not a shared bias."""
from p4515_comparators import *
T15=R15/'transfer'
TRANS=dict(control=BASELINE15,helpers=file_sha(HERE/'p4515_comparators.py'),goal='P4514 late endpoint 59.78% within-genus pair hit is a descriptive two-color ranking. Does it survive lexical controls, remain without the last layer and anticipate a different prompt under a different name?',
    data='Reuse P4514 right-padded 85 different-color genera, 59 families. Read actual RMS norm and 11 score groups at answer column. Fixed late hs33..40 inclusive, early hs20..27, and pre-final hs33..39. Score layers separately before averaging assignment accuracy. Known alternatives for scoring only. Compare both with other-reference controls and report unconstrained top answers. Exposed, post hoc.',
    response='Target the actual final difference of centered 11-group logits, A minus B. Mean hs33..39 logits from another name and/or wording. Fit a single nonnegative gain on other families only. R=1-SSE/energy. Compare zero, early, spelling, wrong orientation. Also predict unique full-vocabulary top color by opposite input and report shared answer controls.',
    rule='Test one locked route: before-final window over all held genera and family-outside group. Reference assignment >=.60 and gains >=.05 with paired 95% family lower>0 vs all lexical/frequency controls and early. Cross wording + name R>=.10 with gain>=.05 lower>0 above early, zero and spelling. No tuning; 4000 family resamples seed4475.')
def transfer(q,log):
    items=read(RD/'questions.json');m={x['taxon']:x for x in ref15()}
    samples=[m[r['taxon']] for r in items[:680:4]];f=np.array([v['family'] for v in samples[::2]])
    independent=~np.isin(f,[r['family'] for r in items[2040:2720:4]])
    need(independent.sum()==47 and len(set(f))==59,'families')
    y=np.array([v['gold'] for v in samples])
    ctrl,supp,nt=baselines15(samples);ctrl={k:np.repeat(v[:,None],2,axis=1) for k,v in ctrl.items()}
    levels=[*range(20,28),*range(33,41)]
    files15(RD,[f'hs{l}.npy' for l in levels]);lens,_=native_weights(q)
    def reshape(z):return z.reshape(2,170,2,-1).transpose(1,0,2,3)
    x=[]
    for k,l in enumerate(levels):
        a=np.load(RD/f'hs{l}.npy',mmap_mode='r')[:1360:2,3]
        x.append(reshape(lens(f64(a).astype('f'))).astype(float))
        if k%5==0:log('hs'+str(l),k+1,17)
    raw=reshape(np.load(RD/'scores.npy')[:1360:2])
    x=np.stack(x);actual=raw[...,:11].astype(float);full=winner15(raw,q)
    need(np.array_equal(peak15(x[-1]),peak15(actual)),'replay')
    models=dict(ctrl,early=x[:8].mean(0),prefinal=x[8:-1].mean(0),late=x[8:].mean(0),final=actual)
    def diff(z):return centered15(z[::2]-z[1::2])
    margins={k:pairMargin15(z,y) for k,z in models.items()}
    rates={k:average15(flips15(t)) for k,t in margins.items()}
    for name,v in [('early',x[:8]),('prefinal',x[8:-1]),('late',x[8:])]:
        rates[name]=np.mean([average15(flips15(pairMargin15(z,y))) for z in v],axis=0)
    files15(BASE14/'corrected/local',['conclusion.json'])
    eq(rates['late'].mean(),read(BASE14/'corrected/local/conclusion.json')['scopes']['all']['by']['NP_end'][0])
    rows=[];table=[];out={}
    target=diff(actual)
    def reorder(z,key):
        if key=='name':return z[:,:,::-1]
        if key=='form':return z[:,::-1]
        return z[:,::-1,::-1]
    for label,mask in [('all',np.ones(85,bool)),('outside',independent)]:
        ff=f[mask];aa=target[mask];tests={};modes={}
        for key,z in models.items():
            estimate=peak15(z)
            top=(estimate==y[:,None,None]).reshape(85,2,-1).mean((1,2))
            tests[key]=dict(rate=ci15(rates[key][mask],ff),gain=ci15((rates['prefinal']-rates[key])[mask],ff),
                hard=ci15(top[mask],ff))
            table.append(dict(scope=label,metric='reference',test=key,estimate=tests[key]['rate'][0],lower=tests[key]['rate'][1],upper=tests[key]['rate'][2]))
        for route in ['form','name','both']:
            guesses={k:cross15(reorder(diff(z),route),target,f)[mask] for k,z in models.items() if k not in ['late','final']}
            guesses.update(zero=aa*0,wrong=-guesses['prefinal'])
            modes[route]={};loss=norm(aa-guesses['prefinal'])
            top=reorder(full,route)
            for key,z in guesses.items():
                eval0=grouped15(aa,ff)(z)
                gain=ratio(norm(aa-z)-loss,norm(aa),ff)
                modes[route][key]=dict(R=eval0,gain=gain)
                table.append(dict(scope=label,metric=route,test=key,estimate=eval0[0],lower=eval0[1],upper=eval0[2]))
            hit=((full==top)&(full>=0)).reshape(85,-1).mean(1)
            swap=((full==top[np.arange(170)^1])&(full>=0)).reshape(85,-1).mean(1)
            modes[route]['full']=dict(hit=ci15(hit[mask],ff),peer=ci15(swap[mask],ff),gain=ci15((hit-swap)[mask],ff))
            if label=='all':
                for i in range(85):
                    rows.append(dict(case=route+'_'+str(i),family=f[i],genus=samples[2*i]['genus'],outside=bool(independent[i]),
                      nameA=samples[2*i]['taxon'],nameB=samples[2*i+1]['taxon'],late=rates['late'][i],prefinal=rates['prefinal'][i],
                      spell=rates['spelling'][i],hit=hit[i],peer=swap[i],error=loss[i],energy=norm(aa)[i]))
        def pass15(r):return r['gain'][0]>=.05 and r['gain'][1]>0
        out[label]=dict(reference=tests,transfer=modes,passed=bool(tests['prefinal']['rate'][0]>=.6 and
            all(pass15(tests[k]) for k in [*ctrl,'early']) and modes['both']['prefinal']['R'][0]>=.1 and
            all(pass15(modes['both'][k]) for k in ['early','zero','spelling','heldSpell'])))
    log('summary',17,17)
    return dict(scopes=out,external=nt),rows,table
if __name__=='__main__':stage15(T15,transfer,TRANS,[A15])
