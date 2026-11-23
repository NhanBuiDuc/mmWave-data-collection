set -e
export PYTHONPATH=src
PY="D:/miniconda/envs/ncs2/python.exe"
S=results/bpstudy/study_v3; R=results/bpstudy/runs_v3
mkdir -p $R
$PY -X utf8 -m radarpipe.bpstudy manifest --train recordings/sessions/20261005_Manh_lan1 --test recordings/5min/20261102_Jeff_lan1 --out $S
$PY -X utf8 -c "
import numpy as np, json
from pathlib import Path
from radarpipe.bpstudy import data, variants
P = json.loads(Path('$S/protocol.json').read_text(encoding='utf-8'))
out = {}
for f in P['sessions']:
    for k, v in variants.build(data.cube(Path(f))).items():
        out.setdefault(k, []).append(v)
np.savez_compressed('$S/variants.npz', **{k: np.concatenate(v) for k, v in out.items()})
print('variants', {k: np.concatenate(v).shape for k, v in out.items()})
"
EXP=$($PY -c "
sets = ['phys','rdm4','rdm4mov','circampm','pca','sbpset','dbpset','all']
opts = (('ridge',''),('ridge','_qn'),('ridge','_cmix'),('ridge','_cv'),('ridge','_B'),('ridge','_sn'),('ridge','_qn_sn'),('knn',''),('knn','_sn'),('krr',''),('krr','_sn'))
print(','.join(f'{m}_{s}{o}' for s in sets for m, o in opts))")
TNN=$($PY -c "print(','.join(['tnn_'+s for s in ['phys','rdm4','rdm4mov','circampm','pca','sbpset','dbpset','all']]+['tnn_'+s+'_sn' for s in ['phys','rdm4','rdm4mov','circampm','pca','sbpset','dbpset','all']]+['dbranch']))")
CNN=$($PY -c "import torch; from radarpipe.bpstudy.train import ARMS; print(','.join(ARMS))")
$PY -X utf8 -m radarpipe.bpstudy exp --study $S --arms "$EXP" --seeds 0 --out $R
$PY -X utf8 -m radarpipe.bpstudy exp --study $S --arms "$TNN" --seeds 0,1,2 --out $R
$PY -X utf8 -m radarpipe.bpstudy train --study $S --arms "$CNN" --seeds 0,1,2 --out $R
echo DONE
