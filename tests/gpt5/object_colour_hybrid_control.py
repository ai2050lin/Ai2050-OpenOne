"""Select a BF16 sham from local endpoints without consulting later model outputs."""
from dataclasses import dataclass

import numpy as np

from object_colour_route_dose import bf16, widen
from object_colour_route_reflect_math import balanced_mask, metrics, weights


@dataclass(frozen=True)
class Control:
    mode: str
    endpoint: np.ndarray | None
    reflection_status: str
    ratio: float | None
    cosine: float | None
    intended_cosine: float | None


def select_control(original, blocked, rotated, *, seed):
    """Prefer exact support-preserving reflection, then a verified archived-style rotation."""
    if any(v.shape != (5120,) or v.dtype != np.uint16 for v in (original, blocked, rotated)):
        raise ValueError('The three endpoints must be 5120 BF16 words each')

    base = widen(original)
    actual = widen(blocked) - base
    energy = weights(actual)
    total = sum(energy.values())
    if not total:
        return Control('zero', original.copy(), 'zero', None, None, None)

    reflected = bf16(base - actual)
    eligible = np.flatnonzero((actual != 0) & (widen(reflected) - base == -actual)).tolist()
    mask, flipped_energy, upper = balanced_mask(energy, eligible, total, seed)
    if 9 * total <= 20 * flipped_energy <= 11 * total:
        endpoint = np.where(mask, reflected, blocked)
        direction = np.where(mask, -actual, actual)
        if not np.array_equal(widen(endpoint) - base, direction):
            raise ValueError('The delivered reflection differs from its exact sign mask')
        return Control('reflection', endpoint, 'witness', 1., (total - 2 * flipped_energy) / total, 1.)

    status = 'impossible_energy' if 20 * upper < 9 * total else 'unresolved_search'
    direction = np.roll(actual, 173)
    direction[::2] *= -1
    audit = metrics(base, rotated, actual, direction)
    if audit['passed'] and audit['intended_cosine'] >= .95:
        return Control('rotation', rotated.copy(), status, audit['ratio'], audit['cosine'], audit['intended_cosine'])
    return Control('unmatched', None, status, audit['ratio'], audit['cosine'], audit['intended_cosine'])
