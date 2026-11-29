"""Predict real measurements across distinct study specimens and preserve failed controls."""
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
import gzip
import json
import re
import time
import sys
import numpy as np
from bird_spectra_pilot import D,ENTRY
from bird_part_material import checked_dir,read,save,file_sha,digest
from bird_spectrum_rows import sheets,rows,strings

WAVE=list(range(400,701,2));METHODS=('other_species_patch','same_species_pooled','same_patch','wrong_patch')
def good(s):return str(s).strip() if str(s).strip().casefold() not in ('','?','na','n/a','none','unknown','-','nan','0','not available') else ''
def run(fraction_audit=False, identity_audit=False, voucher_only=False):
    output=D/('voucher-audit' if voucher_only else 'identity-audit' if identity_audit else 'scale-audit') if fraction_audit else D
    checked_dir(output,500*2**20,operation='跨真实标本的光谱复算')
    plan=read(D/'protocol.json');assert file_sha(ENTRY)==plan['entrypoint_sha256']
    source=read(D/'source.json');p=next(D.glob('*.xlsx'));assert file_sha(p)==source[p.name]['sha']
    assert read(D/'registration.json')['state']=='running'
    save(output/'measurement-version.json',dict(scoring=file_sha(Path(__file__)),reader=file_sha(Path(__file__).with_name('bird_spectrum_rows.py')),fraction_audit=fraction_audit,identity_audit=identity_audit,voucher_only=voucher_only))
    counts=Counter();rawsex=Counter();age_notes=Counter();sums={};nscan=Counter();origin=defaultdict(list);ids=defaultdict(set);catalogs=defaultdict(set)
    species=set();families=set();range_lo=float('inf');range_hi=-float('inf');allpatches=Counter();nrows=0;begin=time.monotonic()
    signatures=set();duplicates=0;scan_owners={};suspects=set();holder=defaultdict(set)
    log=output/'output.log'
    def msg(s):
        print(s,flush=True)
        with log.open('a',encoding='utf8') as f:f.write(s+'\n')
    msg('Starting physical readings: 1 workbook, 151 visible-band samples, CPU.')
    with ZipFile(p) as z:
        assert len(sheets(z))==1
        it=rows(z,next(iter(sheets(z).values())),strings(z));_,header=next(it)
        columns={n:i for i,n in enumerate(header)};ws=[columns[str(n)] for n in WAVE]
        for nr,vals in it:
            if not any(vals):continue
            nrows+=1;vals+=['']*(len(header)-len(vals))
            get=lambda k:good(vals[columns[k]])
            sp=get('JetzSpecies').replace('_',' ').strip();sexcode=get('Sex').casefold();rawsex[sexcode]+=1
            sx={'m':'male','male':'male','f':'female','female':'female'}.get(sexcode)
            patch=get('Patch recoded 9Apr25').casefold();ind=get('Individual');voucher=get('Museum_CatNum')
            if voucher_only:
                choices={v.strip().upper() for v in (voucher,ind) if re.fullmatch(r'MNHN[-A-Z0-9]+',v.strip().upper()) and any(c.isdigit() for c in v) and 'ASSIGN' not in v.upper()}
                if len(choices)!=1:counts['missing unique MNHN specimen identifier']+=1;continue
                voucher=choices.pop()
                holder[voucher].add((sp,sx or '?',voucher))
            if sp:species.add(sp)
            if get('Family3'):families.add(get('Family3'))
            if patch:allpatches[patch]+=1
            if not sp or len(sp.split())!=2:counts['unresolved species']+=1;continue
            if not sx:counts['unresolved sex']+=1;continue
            if not ind and not voucher:counts['unresolved individual']+=1;continue
            if not patch:counts['unresolved patch']+=1;continue
            try:curve=np.array([float(vals[k]) for k in ws])
            except ValueError:counts['missing visible wavelength']+=1;continue
            if not np.isfinite(curve).all() or curve.min()<0 or curve.max()>(1.05 if fraction_audit else 105) or curve.sum()<=0:
                counts['invalid reflectance']+=1;continue
            range_lo=min(range_lo,float(curve.min()));range_hi=max(range_hi,float(curve.max()))
            if ind and voucher:catalogs[(sp,sx,ind)].add(voucher)
            indiv=voucher if voucher else ind
            k=sp,sx,indiv,patch;raw_id=(sp,sx,indiv);ids[raw_id].add(('voucher' if voucher else 'study ID',ind,voucher))
            counts['valid']+=1;sig=(k,curve.tobytes())
            if identity_audit:
                prior=scan_owners.setdefault(sig[1],raw_id)
                if prior!=raw_id:suspects.update((raw_id,prior))
            if sig in signatures:duplicates+=1
            signatures.add(sig)
            if k in sums:sums[k]+=curve
            else:sums[k]=curve.copy()
            nscan[k]+=1;origin[k].append(nr)
            if nrows%10000==0:msg(f'parsed {nrows} worksheet rows in {time.monotonic()-begin:.0f}s, worksheet scan continues')
    # Equalize mass over repeated scans; keep each raw row ID for reproducibility.
    ambiguous_ids=set()
    if voucher_only:
        ambiguous_ids={t for vs in holder.values() if len(vs)>1 for t in vs}
        suspects.update(t for t in ambiguous_ids if t in ids)
    keys=sorted(k for k in sums if k[:3] not in suspects);values=np.array([sums[k]/nscan[k] for k in keys],dtype=float).reshape(-1,len(WAVE))
    if identity_audit:save(output/'duplicate-specimens.json',sorted(suspects))
    normalized=values/values.sum(1,keepdims=True) if len(values) else values.copy()
    np.savez_compressed(output/'specimen-curves.npz',wavelengths=np.array(WAVE),reflectance=values)
    meta=[dict(species=k[0],sex=k[1],individual=k[2],patch=k[3],source_rows=origin[k],identity_evidence=sorted(ids[k[:3]])) for k in keys];save(output/'specimen-index.json',meta)
    by_sp=defaultdict(lambda:defaultdict(dict));pos={k:j for j,k in enumerate(keys)}
    for j,(sp,sx,ind,patch) in enumerate(keys):by_sp[sp,sx][ind][patch]=j
    # Preserve both amplitude and shape: unit-area normalisation occurs per individual/patch before pooling.
    dual=np.stack((normalized,values),axis=1)
    peers=defaultdict(dict)
    for (sp,sx),members in by_sp.items():
        per_patch=defaultdict(list)
        for ind,dd in members.items():
            for patch,j in dd.items():per_patch[patch].append(j)
        for patch,js in per_patch.items():peers[sx,patch][sp]=dual[js].mean(0)
    effects=defaultdict(lambda:defaultdict(list));cases=[];miss=Counter();agency=Counter()
    for j,(sp,sx,ind,patch) in enumerate(keys):
        others={i:dd for i,dd in by_sp[sp,sx].items() if i!=ind}
        correct=[d[patch] for d in others.values() if patch in d]
        rivals=sorted(t for t in by_sp[sp,sx][ind] if t!=patch and sum(t in d for d in others.values())>=2)
        background=[v for name,v in peers[sx,patch].items() if name!=sp]
        reason='';rec=dict(row=j,species=sp,sex=sx,individual=ind,patch=patch,support=len(correct))
        if len(correct)<2:reason='fewer than two other same-species, same-sex specimens at target patch'
        elif not rivals:reason='no competing measured patch with two other donors'
        elif len(background)<2:reason='fewer than two other species for the same sex and patch'
        if reason:rec['missing']=reason;miss[reason]+=1;cases.append(rec);continue
        wrong=min(rivals,key=lambda t:digest([3156,sp,sx,ind,patch,t]))
        means=[np.mean(background,axis=0),np.mean([dual[list(d.values())].mean(0) for d in others.values()],axis=0),
               dual[correct].mean(0),np.mean([dual[d[wrong]] for d in others.values() if wrong in d],axis=0)]
        losses=np.mean((np.asarray(means)-dual[j])**2,axis=2)
        effects[sp][sx,ind].append(losses);agency[sx]+=1
        rec.update(wrong=wrong,donor_ids=[i for i,d in others.items() if patch in d],other_species=len(background),
            mse=losses[:,0].tolist(),rmse_pct=np.sqrt(losses[:,1]).tolist())
        cases.append(rec)
    with gzip.open(output/'case_results.jsonl.gz','wt',encoding='utf8') as f:
        for rec in cases:f.write(json.dumps(rec,separators=(',',':'))+'\n')
        if not cases:f.write(json.dumps({'missing':'No complete identified individual patches; see source and exclusion table'})+'\n')
    genus=defaultdict(list)
    for sp,inds in effects.items():genus[sp.split()[0]].append(np.mean([np.mean(v,axis=0) for v in inds.values()],axis=0))
    gkeys=sorted(genus);g=np.asarray([np.mean(genus[k],axis=0) for k in gkeys]);comparisons={};summary={}
    if len(g):
        rng=np.random.default_rng(3156);boot=rng.integers(len(g),size=(10000,len(g)))
        for k,method in enumerate(METHODS):
            summary[method]=dict(mean_normalized_mse=float(g[:,k,0].mean()),root_mean_mse_pct=float(np.sqrt(g[:,k,1].mean())))
            if k==2:continue
            diff=g[:,k,0]-g[:,2,0];ci=np.quantile(diff[boot].mean(1),[.005,.995])
            comparisons[method]=dict(diff=float(diff.mean()),ci99=ci.tolist(),positive=int((diff>0).sum()),passed=bool(len(g)>=24 and ci[0]>0 and (diff>0).mean()>.5))
    rep=dict(run=read(D/'registration.json')['id'],state='completed',physical_only=True,source_sha=file_sha(p),worksheet_rows=nrows,
        total_named_species=len(species),family_names=len(families),raw_sex=rawsex,all_patches=allpatches,exclusions=counts,duplicate_scan_rows=duplicates,
        valid_range=[range_lo,range_hi] if len(values) else [],individuals=len(ids)-len(suspects),duplicate_id_exclusions=len(suspects),patch_curves=len(keys),conflicting_voucher_links=sum(len(v)>1 for v in catalogs.values()),
        scored_patches=sum(agency.values()),scored_individuals=sum(len(v) for v in effects.values()),scored_species=len(effects),scored_genera=len(genus),
        primary=bool(comparisons and all(z['passed'] for z in comparisons.values())),loss=summary,comparisons=comparisons,missing_controls=miss,scored_sex=agency)
    save(output/'conclusion.json',rep);msg('Complete '+json.dumps({k:rep[k] for k in ('worksheet_rows','patch_curves','scored_genera','primary','comparisons')}))
if __name__=='__main__':
    strict='--voucher-audit' in sys.argv
    run('--fraction-audit' in sys.argv or '--identity-audit' in sys.argv or strict,'--identity-audit' in sys.argv or strict,strict)
