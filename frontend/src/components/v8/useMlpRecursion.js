import {useState} from 'react';

import {useApi} from '../app/rdc_fusion/api.js';
import {firstReplicatedUnit, readRecursionSteps, RECURSION_SNAPSHOT, recursionWeightLinks} from './mlpRecursion.js';
import {useB35Features, useB35Report, useB35Unit} from './useB35RecursiveArchives.js';

export function useMlpRecursion({active, snapshot, width, selectedUnit}) {
  const [split, setSplit] = useState('lockbox');
  const [frame, setFrame] = useState(0);
  const [step, setStep] = useState(1);
  const [anchor, rememberUnit] = useState(null);
  const matched = snapshot === RECURSION_SNAPSHOT;
  const enabled = active && matched;
  const archive = useApi(enabled ? '/api/traces/research-space' : null);
  const features = useB35Features(archive.data, snapshot, enabled);
  const report = useB35Report(features.stage?.report_sha256);
  const index = features.data?.unit_count === width ? features.data : null;
  const unitId = selectedUnit ?? anchor ?? firstReplicatedUnit(index);
  const unit = useB35Unit(index, unitId);
  const steps = readRecursionSteps(report.data, snapshot, split, frame);
  const track = enabled && steps.length ? {steps, step, setStep} : null;
  const links = recursionWeightLinks(unit.data, width);
  return {
    matched, archive, features, report, index, unit, unitId, track, links, frame, setFrame, split, rememberUnit,
    chooseSplit: value => {setSplit(value); setStep(1);},
  };
}
