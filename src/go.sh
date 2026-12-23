#!/bin/bash
# go.sh RUN TRAIN集 STEPS [其他参数]: 完整训练(崩溃自动从 last.pt 续, 最多 2 次) + 全部测试集评测
cd "$(dirname "$0")"; PY=${PY:-python}; O=../runs/$1; mkdir -p $O; rm -f $O/STATUS
for k in 0 1 2; do
 [ $k = 0 ] || { [ -f $O/last.pt ] || break; echo "== 第 $k 次续训 $(date)" >> $O/train.log; }
 $PY train.py --run $1 --resume 1 --train $2 --bsec 1600 --steps $3 --ev 2500 ${@:4} >> $O/train.log 2>&1 && D=1 && break
done
[ "$D" = 1 ] && $PY eval.py $1 aishell1,thchs,aishell1_noisy,thchs_noisy,a3new,cv_new,cv_short > $O/eval.log 2>&1 && echo OK > $O/STATUS || echo FAIL > $O/STATUS
