set -e
# Study folder with all 15 labelled sessions of 14 subjects (train: the 13 earlier subjects in study13's session order,
# test: Bao of 05/11): window maps; variants = study13's (same rows, same order: checked) + Bao's (no BP printed).
export PYTHONPATH=src
PY="D:/miniconda/envs/ncs2/python.exe"
S=results/bpstudy/study14
$PY -X utf8 -m radarpipe.bpstudy manifest --train recordings/sessions/20261005_Manh_lan1 recordings/5min/20261102_Jeff_lan1 \
    recordings/5min/20261103_phuoc_thien_lan1 recordings/5min/20261103_Farchan_lan1 recordings/5min/20261103_Leon_lan1 \
    recordings/5min/20261103_Tin_lan1 recordings/5min/20261103_YingLi_lan1 \
    recordings/5min/20261104_Ha_lan1 recordings/5min/20261104_Phuc_lan1 recordings/5min/20261104_Minh_lan1 \
    recordings/5min/20261105_Phat_lan1 recordings/5min/20261105_Manh_lan1 \
    recordings/5min/20261105_SamChen_lan1 recordings/5min/20261105_ChengChun_lan1 \
    --test recordings/5min/20261105_Bao_lan1 --out $S
$PY -X utf8 -c "
import torch
import numpy as np, pandas as pd, json, os
from pathlib import Path
from radarpipe.bpstudy import data, variants, features
S, P13 = Path('$S'), Path('results/bpstudy/study13')
m13, m14 = pd.read_csv(P13 / 'manifest.csv'), pd.read_csv(S / 'manifest.csv')
n = len(m13)
assert (m14.session_id.iloc[:n].to_numpy() == m13.session_id.to_numpy()).all() and (m14.window_id.iloc[:n].to_numpy() == m13.window_id.to_numpy()).all()
assert (m14.session_id.iloc[n:] == '20261105_Bao_lan1').all()
c = data.cube(Path('recordings/5min/20261105_Bao_lan1'))
v = variants.build(c)
v['physmc'] = features.window_features_mc(c)
z = np.load(P13 / 'variants.npz')
out = {k: np.concatenate([z[k], v[k]]) for k in z.files}
assert all(len(a) == len(m14) for a in out.values())
np.savez_compressed(S / 'variants_tmp.npz', **out)
os.replace(S / 'variants_tmp.npz', S / 'variants.npz')
print('variants', {k: a.shape for k, a in out.items()})
"
echo DONE
