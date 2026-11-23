set -e
# The arms whose feature sets hold ampm (all, mcall), re-run on the existing 7-subject leave-one-out studies after the
# ampm fix (bpstudy.experiments.blocks masks the stale ratios); results next to the old ones in loso7/runs_fix_<test>.
export PYTHONPATH=src
PY="D:/miniconda/envs/ncs2/python.exe"
for TEST in tin yingli leon farchan thien jeff manh; do
  S=results/bpstudy/loso7/study_$TEST; R=results/bpstudy/loso7/runs_fix_$TEST
  mkdir -p $R
  $PY -X utf8 -m radarpipe.bpstudy exp --study $S --arms "tnn_all_sn,tnn_mcall_sn" --seeds 0,1,2 --out $R
done
echo DONE
