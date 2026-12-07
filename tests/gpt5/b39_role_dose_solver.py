"""Inverse matching on the realized BF16 residual for the frozen U16269 controls."""
import hashlib

import numpy as np


def choose_units(engine, block, mid, clean, zero, render, pool, clock):
    """Bracket from zero, then solve each candidate on the actual native GEMM."""
    t = engine.t
    result = clean.clone()
    chosen = [None]*len(mid)
    target = (zero.float()-clean.float()).norm(dim=1)
    pending = target >= .01
    edit = mid.clone()
    for unit in pool:
        if not bool(pending.any()):
            break
        norm = block.mlp.down_proj.weight[:, unit].float().norm()
        if float(norm) == 0.:
            continue
        base = mid[:, -1, unit]
        toward = t.where(base >= 0, -1., 1.)
        original_half = None
        for flip in (False, True):
            if not bool(pending.any()):
                break
            step = toward * target/norm
            if flip:
                step = -step

            def evaluate(alpha, participating):
                clock()
                value = t.where(participating, base.float()+step*alpha, base).to(base.dtype)
                edit[:, -1, unit] = value
                after = render(edit)
                amount = (after.float()-clean.float()).norm(dim=1)
                in_band = participating & ((amount-target).abs() <= .05*target)
                for j in t.nonzero(in_band, as_tuple=True)[0].tolist():
                    if chosen[j] is not None:
                        continue
                    amp = float(value[j].float()-base[j].float())
                    estimate = float(step[j])
                    chosen[j] = dict(unit=unit, direction='away' if flip else 'toward',
                                     multiplier=float(alpha[j]), actual_multiplier=amp/estimate if estimate else None,
                                     edited_bf16=float(value[j]), dose=float(amount[j]),
                                     original_half_toward_dose=float(original_half[j]) if original_half is not None else None)
                    result[j] = after[j]
                return amount, in_band

            half = t.full_like(target,.5)
            amount_half, hit_half = evaluate(half, pending)
            if not flip:
                original_half = amount_half.clone()
                # This first evaluation is in the old interval and did not yet carry its diagnostic.
                for j in t.nonzero(hit_half,as_tuple=True)[0].tolist():
                    chosen[j]['original_half_toward_dose'] = float(amount_half[j])
            pending &= ~hit_half
            below = t.where(amount_half<target, half, t.zeros_like(target))
            above = t.where(amount_half<target, t.full_like(target,1.5), half)
            bracket = pending & (amount_half>=target)
            for cap in (1.5, 3., 6.):
                active = pending & ~bracket
                if not bool(active.any()):
                    break
                proposal = t.full_like(target,cap)
                amount, hit = evaluate(proposal,active)
                pending &= ~hit
                new_high = active & (amount>=target)
                above = t.where(new_high,proposal,above)
                below = t.where(active & ~new_high,proposal,below)
                bracket |= new_high
            for _ in range(16):
                active = pending & bracket
                if not bool(active.any()):
                    break
                center = (above+below)*.5
                amount, hit = evaluate(center,active)
                pending &= ~hit
                above = t.where(active & (amount>=target),center,above)
                below = t.where(active & (amount<target),center,below)
            # At a grid discontinuity inspect both ends and the neighboring BF16 codes.
            # Bit-step spacing is unequal near zero and exponent transitions.
            unresolved = pending & bracket
            if bool(unresolved.any()):
                for boundary in (below, above):
                    point = (base.float()+step*boundary).to(t.bfloat16)
                    for direction in (-1,1):
                        ref = t.full_like(point, float('inf')*direction)
                        neighbor = point
                        for _ in range(3):
                            neighbor = t.nextafter(neighbor,ref)
                            alpha = (neighbor.float()-base.float())/step.where(step!=0,t.ones_like(step))
                            active = pending & unresolved & (alpha>0) & (alpha<=6.)
                            if bool(active.any()):
                                _, hit = evaluate(alpha,active)
                                pending &= ~hit
            edit[:, -1, unit] = base
    return result, chosen


def choose_rotation(clean, zero, case_ids):
    """Match the original seeded orthogonal direction, then use preordered reserve directions."""
    import torch

    residual = clean.clone()
    chosen = []
    for index, case in enumerate(case_ids):
        target = zero[index].float()-clean[index].float()
        dose = float(target.norm())
        if dose == 0:
            chosen.append('exact_zero')
            continue
        choice = None
        for attempt in range(8):
            name = f'1626904/{case}' if attempt == 0 else f'1626904/{case}/reserve/{attempt}'
            seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'big')
            rng = np.random.default_rng(seed)
            direction = torch.as_tensor(rng.standard_normal(len(target)),device=clean.device,dtype=torch.float32)
            direction -= (torch.dot(direction,target)/torch.dot(target,target))*target
            direction *= dose/direction.norm()
            alpha = torch.arange(1,301,device=clean.device,dtype=torch.float32)/200
            choices = (clean[index].float()+alpha[:,None]*direction).to(clean.dtype)
            delta = choices.float()-clean[index].float()
            norm = delta.norm(dim=1)
            rel = (norm-dose).abs()/dose
            cosine = (delta@target).abs()/(norm*dose).clamp_min(1e-12)
            eligible = torch.nonzero((rel<=.05)&(cosine<=.10),as_tuple=True)[0].tolist()
            if eligible:
                position = min(eligible,key=lambda j:(float(rel[j]),abs(j-199),j))
                residual[index] = choices[position]
                choice = dict(attempt=attempt,multiplier=float(alpha[position]),dose=float(norm[position]),
                              cosine=float(cosine[position]))
                break
        chosen.append(choice)
    return residual, chosen
