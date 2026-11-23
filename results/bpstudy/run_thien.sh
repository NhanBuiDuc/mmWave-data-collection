set -e
# Held-out test on the third labelled subject (phuoc_thien, 5-min plan, v2 config). The arms are fixed BEFORE looking at
# this subject: the baselines, the best40 CNN, the phys ridge and the 19 arms that beat the training mean on Jeff.
export PYTHONPATH=src
PY="D:/miniconda/envs/ncs2/python.exe"
MANH=recordings/sessions/20261005_Manh_lan1
JEFF=recordings/5min/20261102_Jeff_lan1
THIEN=recordings/5min/20261103_phuoc_thien_lan1
ARMS="ridge_phys,knn_phys,ridge_rdm4_qn,ridge_rdm4_qn_sn,ridge_rdm4mov_qn,ridge_rdm4mov_sn,ridge_rdm4mov_qn_sn,ridge_mcset_qn,ridge_mcset_qn_sn"
TNN="tnn_rdm4mov,tnn_all,tnn_rdm4_sn,tnn_rdm4mov_sn,tnn_all_sn,tnn_mcset,tnn_mcset_sn,tnn_mcall_sn"
CNN="A,A_aug"
for TAG in manh manhjeff; do
  S=results/bpstudy/study_thien_$TAG; R=results/bpstudy/runs_thien_$TAG
  mkdir -p $R
  if [ $TAG = manh ]; then TRAIN="$MANH"; else TRAIN="$MANH $JEFF"; fi
  $PY -X utf8 -m radarpipe.bpstudy manifest --train $TRAIN --test $THIEN --out $S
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
  $PY -X utf8 -m radarpipe.bpstudy exp --study $S --arms "$ARMS" --seeds 0 --out $R
  $PY -X utf8 -m radarpipe.bpstudy exp --study $S --arms "$TNN" --seeds 0,1,2 --out $R
  $PY -X utf8 -m radarpipe.bpstudy train --study $S --arms "$CNN" --seeds 0,1,2 --out $R
done
echo DONE
