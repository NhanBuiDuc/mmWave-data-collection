set -e
# Study folder with all 14 labelled sessions of 13 subjects (train: the 11 earlier subjects, Manh with both sessions;
# test: SamChen and ChengChun of 05/11, PREREG_next.md): window maps + variants for the bpfeat bench (no BP printed).
export PYTHONPATH=src
PY="D:/miniconda/envs/ncs2/python.exe"
S=results/bpstudy/study13
$PY -X utf8 -m radarpipe.bpstudy manifest --train recordings/sessions/20261005_Manh_lan1 recordings/5min/20261102_Jeff_lan1 \
    recordings/5min/20261103_phuoc_thien_lan1 recordings/5min/20261103_Farchan_lan1 recordings/5min/20261103_Leon_lan1 \
    recordings/5min/20261103_Tin_lan1 recordings/5min/20261103_YingLi_lan1 \
    recordings/5min/20261104_Ha_lan1 recordings/5min/20261104_Phuc_lan1 recordings/5min/20261104_Minh_lan1 \
    recordings/5min/20261105_Phat_lan1 recordings/5min/20261105_Manh_lan1 \
    --test recordings/5min/20261105_SamChen_lan1 recordings/5min/20261105_ChengChun_lan1 --out $S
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
    print(f, flush=True)
np.savez_compressed('$S/variants_tmp.npz', **{k: np.concatenate(a) for k, a in out.items()})
os.replace('$S/variants_tmp.npz', '$S/variants.npz')
print('variants', {k: np.concatenate(a).shape for k, a in out.items()})
"
echo DONE
