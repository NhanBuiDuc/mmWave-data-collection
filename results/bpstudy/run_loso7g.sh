set -e
# Leave one subject out over the 7 labelled subjects with the radar quality gate (recorder/process.WEAK_*,
# bpfeat/run_round14_gate.py): Farchan (weak heartbeat) is never in a training set; his own fold is the median.
export PYTHONPATH=src
PY="D:/miniconda/envs/ncs2/python.exe"
declare -A SES=([manh]=recordings/sessions/20261005_Manh_lan1 [jeff]=recordings/5min/20261102_Jeff_lan1
                [thien]=recordings/5min/20261103_phuoc_thien_lan1 [farchan]=recordings/5min/20261103_Farchan_lan1 [leon]=recordings/5min/20261103_Leon_lan1
                [tin]=recordings/5min/20261103_Tin_lan1 [yingli]=recordings/5min/20261103_YingLi_lan1)
ARMS="ridge_phys,ridge_rdm4_qn"
TNN="tnn_all_sn"
CNN="A,A_aug"
for TEST in ${FOLDS:-tin yingli leon thien jeff manh}; do
  TRAIN=""; for P in manh jeff thien leon tin yingli; do [ $P != $TEST ] && TRAIN="$TRAIN ${SES[$P]}"; done
  S=results/bpstudy/loso7g/study_$TEST; R=results/bpstudy/loso7g/runs_$TEST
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
