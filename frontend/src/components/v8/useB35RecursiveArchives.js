import {useApi} from '../app/rdc_fusion/api.js';

export const b35ArtifactPath = hash => /^[0-9a-f]{64}$/.test(hash || '') ? '/api/research-library/artifacts/' + hash : null;

export function useB35Features(archive, snapshot, active) {
  const study = active && archive?.studies?.find(s => s.model_snapshot === snapshot && s.stages?.b35_features?.block === 35);
  const stage = study?.stages?.b35_features;
  const index = useApi(b35ArtifactPath(stage?.index_sha256));
  const doc = index.data;
  return {study, stage, index, data: doc?.schema === 'b35_recursive_feature_arrays.v1' &&
    doc.model_snapshot === snapshot && doc.block === 35 ? doc : null};
}

export function useB35Unit(index, unit) {
  const size = index?.chunk_size;
  const valid = Number.isInteger(unit) && unit >= 0 && unit < index?.unit_count && size > 0;
  const shard = valid ? Math.floor(unit / size) : null;
  const row = useApi(valid ? b35ArtifactPath(index.chunks?.[shard]) : null);
  const doc = row.data;
  const data = valid && doc?.schema === 'b35_recursive_units.v1' && doc.model_snapshot === index.model_snapshot &&
    doc.block === 35 && doc.start === shard * size ? doc.units?.[unit % size] : null;
  return {...row, data: data?.unit === unit ? data : null};
}

export function useB35Report(sha) {
  return useApi(b35ArtifactPath(sha));
}
