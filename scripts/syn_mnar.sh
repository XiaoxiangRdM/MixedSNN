#!/bin/bash

TREATMENTS=(low medium high)
SEEDS=(0 1 2 3 4 5 6 7 8 9)

for T in "${TREATMENTS[@]}"
do
  for SEED in "${SEEDS[@]}"
  do
    python -m experiments.estimation_mnar \
      --missing_treatment ${T} \
      --seed ${SEED} \
      --output_prefix exp_${T}_seed${SEED} \
      --lam 0.05
      
    echo "========================================"
    echo "Finished: treatment=${T}, seed=${SEED}, lambda=0.05"
    echo "========================================"

  done
done

echo "🎉 All experiments finished."
