"""Find and certify exact BF16 reflections at the sites frozen before reading outcomes."""
from collections import Counter, defaultdict
import time

import numpy as np

from object_colour_route_reflect import D, ENTRY, MID, PILOT, MODEL, digest, file_sha, lines, read, save
from object_colour_route_dose import widen, bf16, write_lines


def weights(delta):
    squared={i:(float(delta[i])**2).as_integer_ratio() for i in np.flatnonzero(delta).tolist()}
    shift=max((d.bit_length()-1 for _,d in squared.values()),default=0)
    return {i:n<<(shift+1-d.bit_length()) for i,(n,d) in squared.items()}


def balanced_mask(energy,allowed,total,seed):
    available=sorted(i for i in allowed if 20*energy[i]<=11*total)
    room=sum(energy[i] for i in available)
    best=[];best_sum=0
    rng=np.random.default_rng(seed)
    orders=[sorted(available,key=lambda i:(-energy[i], i)),sorted(available,key=lambda i:(energy[i], i))]
    orders.extend(rng.permutation(available).tolist() for _ in range(8))
    for order in orders:
        for closest in (False,True):
            value=0;slots=[]
            for i in order:
                next_value=value+energy[i]
                if 2*next_value<=total or (closest and abs(2*next_value-total)<abs(2*value-total)):
                    value=next_value;slots.append(i)
            if abs(2*value-total)<abs(2*best_sum-total):
                best=slots;best_sum=value
    mask=np.zeros(5120,dtype=bool);mask[best]=True
    return mask,best_sum,room


def metrics(base,out,actual,ideal):
    got=widen(out)-base
    a=actual.astype(float);v=got.astype(float); clean=ideal.astype(float)
    target=float(np.linalg.norm(a));norm=float(np.linalg.norm(v)); intended=float(np.linalg.norm(clean))
    source=float(np.dot(a,v)/(target*norm)) if target*norm else None
    alignment=float(np.dot(clean,v)/(intended*norm)) if intended*norm else None
    equal=np.abs(got)==np.abs(actual)
    passed=bool(target and norm and abs(norm-target)<=(.1*target if target>=.01 else .01) and abs(source)<=.10)
    return dict(dose=norm,ratio=norm/target if target else None,cosine=source,intended_cosine=alignment,
                absolute_coordinates=int(np.count_nonzero(equal)),new_nonzero=int(np.count_nonzero((a==0)&(v!=0))),passed=passed)


def examine(triple,seed):
    assert triple.shape==(3,5120) and triple.dtype==np.uint16
    r,end,old=triple;base=widen(r);actual=widen(end)-base
    flipped=bf16(base-actual)
    recovered=widen(flipped)-base
    eligible=(actual!=0)&(recovered==-actual)
    square=weights(actual);total=sum(square.values())
    rotate=np.roll(actual,173);rotate[::2]*=-1
    out=dict(archived=metrics(base,old,actual,rotate),antipodal=metrics(base,flipped,actual,-actual),active=len(square),eligible=int(eligible.sum()))
    if not total:
        return out|dict(state='zero',reflection=None,unconstrained=None),end,np.zeros(5120,dtype=bool)
    mask,energy,room=balanced_mask(square,np.flatnonzero(eligible).tolist(),total,seed)
    amp_end=np.where(mask,flipped,end)
    sign=np.where(mask,-actual,actual)
    assert np.array_equal(widen(amp_end)-base,sign)
    measured=metrics(base,amp_end,actual,sign)
    assert measured['absolute_coordinates']==5120 and measured['ratio']==1.
    success=9*total<=20*energy<=11*total
    state='witness' if success else 'impossible_energy' if 20*room<9*total else 'unresolved_search'
    ideal_mask,_,_=balanced_mask(square,square,total,seed)
    unconstrained=np.where(ideal_mask,flipped,end)
    check=metrics(base,unconstrained,actual,np.where(ideal_mask,-actual,actual))
    cert=dict(total=str(total),flipped_energy=str(energy),upper_energy=str(room),
              flipped_fraction=energy/total,max_fraction=room/total,
              feasible_energy=sum(v for i,v in square.items() if eligible[i])/total,
              lower_abs_cosine=max(0.,1-2*room/total),tested_masks=20)
    measured['passed']=success
    return out|dict(state=state,reflection=measured,unconstrained=check,certificate=cert),amp_end,mask


def verified():
    l=read(D/'freeze.json');p=read(D/'protocol.json')
    assert digest(p)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    assert p['analysis']['selection']['freeze']==file_sha(D/'freeze.json')
    assert l['history']==file_sha(D/'history.json') and l['questions']==file_sha(D/'questions.jsonl')
    assert l['tokenizer']==file_sha(MODEL/'tokenizer.json')
    assert all(file_sha(ENTRY.with_name(n))==h for n,h in l['code'].items())
    for folder,data in read(D/'history.json')['parents'].items():
        assert all(file_sha(D.parent/folder/n)==h for n,h in data['files'].items())


def measure():
    verified(); started=time.monotonic()
    qs=lines(D/'questions.jsonl');qmap={v['case_id']:v for v in qs}
    old_fields=PILOT/'calibration-fields.npz';mid_fields=MID/'site-fields.npz'
    found=[];ends=[];masks=[]
    prior=read(MID/'scale-proofs.json')
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log, np.load(old_fields,allow_pickle=False) as z, np.load(mid_fields,allow_pickle=False) as m:
        print('Start exact support preservation, 0 / 644 archived sites.',file=log,flush=True)
        for i,q in enumerate(qs):
            for a in ('native','early'):
                x=z[f'{i}_{a}_endpoints'];assert x.shape==(40,3,5120)
                for j,triple in enumerate(x):
                    address=dict(case=q['case_id'],noun=q['noun'],request=q['condition'],early_arm=a,
                                 layer=j,position=len(q['input_ids'])-1,panel='final',prior_failure=False)
                    info,out,mask=examine(triple,int(digest(address)[:15],16))
                    found.append(address|info);ends.append(out);masks.append(mask)
            elapsed=time.monotonic()-started;done=len(found);eta=(644-done)*elapsed/done
            print(f'{done} / 644 archived sites, elapsed {elapsed:.1f}s, ETA {eta:.1f}s.',file=log,flush=True)
        for item in prior:
            i=item['site_index'];q=qmap[item['case']]
            address=dict(case=item['case'],noun=q['noun'],request=q['condition'],early_arm=item['early_arm'],layer=item['layer'],
                         position=item['position'],panel='middle',prior_failure=item['failed'])
            info,out,mask=examine(m[f'site_{i}_endpoints'],int(digest(address)[:15],16))
            found.append(address|info);ends.append(out);masks.append(mask)
        for i,row in enumerate(found):row['field_row']=i
        assert Counter(r['panel'] for r in found)=={'final':640,'middle':4}
        np.savez_compressed(D/'reflected-endpoints.npz',endpoints=np.stack(ends),flip_mask=np.packbits(masks,axis=-1))
        write_lines(D/'sites.jsonl',found)
        archived={r['case_id']:r for r in lines(PILOT/'case_results.jsonl')}
        per=defaultdict(list)
        for r in found:per[r['case']].append(r)
        records=[]
        for i,q in enumerate(qs):
            cid=q['case_id'];p=archived[cid];raw=widen(z[f'{i}_native_vocab']);first=int(raw.argmax())
            assert first==p['first_id'] and p['input_ids']==q['input_ids']
            rec=q|dict(output=p['output'],eos=p['eos'],first_id=first,b20_bits=p['original_field'],
                       b20_original=widen(np.asarray(p['original_field'],dtype=np.uint16)).tolist(),
                       sites=[r['field_row'] for r in per[cid]],causal_followup=None,model_measured=True)
            records.append(rec)
        write_lines(D/'case_results.jsonl',records)
        results={}
        for panel in ('final','middle'):
            ss=[r for r in found if r['panel']==panel]
            results[panel]=dict(states=Counter(r['state'] for r in ss),comparisons={name:sum(bool(r.get(name) and r[name]['passed']) for r in ss)
                for name in ('archived','antipodal','unconstrained','reflection')})
        result=dict(run=read(D/'registration.json')['id'],n=644,cases=len(records),gpu_forwards=0,panels=results,
                    prior_failures=[r for r in found if r['prior_failure']])
        save(D/'conclusion.json',result)
        print('644 / 644 sites.',results,file=log,flush=True)
        print(results,flush=True)
