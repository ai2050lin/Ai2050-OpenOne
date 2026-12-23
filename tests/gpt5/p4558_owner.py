"""Recover specific by explicitly binding the phase-specific split signature."""
import p4558_specific as analysis
from p4558_base import SPEC,calc,protocol
from p4558_measure import split
if __name__=='__main__':
    analysis.split=split
    spec=dict(SPEC,failed='5d9263af812fc99caab0f87e18bd674de9f1ee00e3fad27e108247f172b544e7',fix='Explicit split import after wildcard, failed specific. Same estimand, data and control requirements.',metric="Primary same gold matched pair R contrast, G=1-SSE/recipient SSE. Paired differences vs wrong plant. Secondary natural F, absolute owner scores, no spelling overlap and dropping joint sham changes. Decision in donor plan. Answers counted per prompt occurrence in pair, NOT as distinct plants.")
    calc(protocol('owner',spec,['owner','specific','donors','measure','joint'],['donors','joint','measure','materials']),analysis.run)
