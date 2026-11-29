"""Encode NumPy scalar result fields without modifying the frozen scorer."""
from datetime import datetime, timezone
from pathlib import Path
import sys
import numpy as np

import eat_association_colour as study
import eat_association_score as score


def json_values(x):
    if isinstance(x,np.generic):
        return x.item()
    if isinstance(x,dict):
        return {k:json_values(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [json_values(v) for v in x]
    return x


def main(command):
    frozen=study.verify()
    assert study.read(study.D/'capacity.json')['gate']
    record=study.D/'serialization-amendment.json'
    if not record.exists():
        assert command=='fit' and not (study.D/'fit-result.json').exists()
        study.save(record,dict(time=datetime.now(timezone.utc).isoformat(),scoring=frozen['scoring'],
            adapter_sha=study.file_sha(Path(__file__)),held_read_before_repair=False,
            issue='JSON encoder rejects NumPy int64 in training coverage. Convert NumPy scalars to equivalent Python scalar types at save only. No input selection or scoring arithmetic changes. The first official fit attempt did not write its coefficients.'))
    score.save=lambda path,value:study.save(path,json_values(value))
    if command=='fit':
        score.fit_human()
    elif command=='evaluate':
        score.evaluate()
    else:
        raise ValueError(command)


if __name__=='__main__':
    main(sys.argv[1])
