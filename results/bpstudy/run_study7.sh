set -e
# Study folder with all 7 labelled sessions (train: the 5 earlier subjects, test: Tin and YingLi, PREREG_tin_yingli.md):
# window maps + variants for the bpfeat bench; then the bpfeat features of the two new sessions (no BP printed).
export PYTHONPATH=src
PY="D:/miniconda/envs/ncs2/python.exe"
S=results/bpstudy/study7
$PY -X utf8 -m radarpipe.bpstudy manifest --train recordings/sessions/20261005_Manh_lan1 recordings/5min/20261102_Jeff_lan1 \
    recordings/5min/20261103_phuoc_thien_lan1 recordings/5min/20261103_Farchan_lan1 recordings/5min/20261103_Leon_lan1 \
    --test recordings/5min/20261103_Tin_lan1 recordings/5min/20261103_YingLi_lan1 --out $S
$PY -X utf8 -c "
import torch
import numpy as np, json, os
from pathlib import Path
from radarpipe.bpstudy import data, variants, features
P = json.loads(Path('$S/protocol.json').read_text(encoding='utf-8'))
out = {}
for f in P['sessions']:
    c = data.cube(Path(f))
    v = variants.build(c)
    v['physmc'] = features.window_features_mc(c)
    for k, a in v.items():
        out.setdefault(k, []).append(a)
np.savez_compressed('$S/variants_tmp.npz', **{k: np.concatenate(a) for k, a in out.items()})
os.replace('$S/variants_tmp.npz', '$S/variants.npz')
print('variants', {k: np.concatenate(a).shape for k, a in out.items()})
"
$PY -X utf8 -c "
import torch
import json, os
import pandas as pd
from radarpipe.bpfeat import experiments as E
out = E.OUT / '05_features'
chain = json.loads((out / 'feature_dictionary.json').read_text(encoding='utf-8'))['chain']
old = pd.read_csv(out / 'features.csv')
new = E.exp02(chain, sessions=[(E.TIN, 'tin'), (E.YINGLI, 'yingli')])
D = pd.concat([old[~old.session.isin([E.TIN.name, E.YINGLI.name])], new], ignore_index=True)
D.to_csv(out / 'features_tmp.csv', index=False)
os.replace(out / 'features_tmp.csv', out / 'features.csv')
RF = E.reading_features(D, E.readings_table())
RF.to_csv(E.OUT / '06_association' / 'reading_features.csv', index=False)
print('reading rows per person', RF.groupby('person').size().to_dict())
"
echo DONE
