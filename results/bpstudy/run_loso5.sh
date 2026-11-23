set -e
# Leave one subject out over all 5 labelled subjects (Manh, Jeff, phuoc_thien, Farchan, Leon): train on the 4 others.
# Arms of run_loso.sh + the best40 CNN members (swa / hrn / logf).
export PYTHONPATH=src
PY="D:/miniconda/envs/ncs2/python.exe"
declare -A SES=([manh]=recordings/sessions/20261005_Manh_lan1 [jeff]=recordings/5min/20261102_Jeff_lan1
                [thien]=recordings/5min/20261103_phuoc_thien_lan1 [farchan]=recordings/5min/20261103_Farchan_lan1 [leon]=recordings/5min/20261103_Leon_lan1)
ARMS="ridge_phys,knn_phys,ridge_rdm4_qn,ridge_rdm4_qn_sn,ridge_rdm4mov_qn,ridge_rdm4mov_sn,ridge_rdm4mov_qn_sn,ridge_mcset_qn,ridge_mcset_qn_sn"
TNN="tnn_rdm4mov,tnn_all,tnn_rdm4_sn,tnn_rdm4mov_sn,tnn_all_sn,tnn_mcset,tnn_mcset_sn,tnn_mcall_sn"
CNN="A,A_aug,A_swa,A_hrn,A_logf"
for TEST in ${FOLDS:-leon farchan thien jeff manh}; do
  TRAIN=""; for P in manh jeff thien farchan leon; do [ $P != $TEST ] && TRAIN="$TRAIN ${SES[$P]}"; done
  S=results/bpstudy/loso5/study_$TEST; R=results/bpstudy/loso5/runs_$TEST
  mkdir -p $R
  $PY -X utf8 -m radarpipe.bpstudy manifest --train $TRAIN --test ${SES[$TEST]} --out $S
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
