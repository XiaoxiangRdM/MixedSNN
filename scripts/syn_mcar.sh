#!/bin/bash

TREATMENTS=(low medium high)
SEEDS=(0 1 2 3 4 5 6 7 8 9)

for T in "${TREATMENTS[@]}"
do
  for SEED in "${SEEDS[@]}"
  do
    python -m experiments.estimation_mcar \
      --missing_treatment ${T} \
      --seed ${SEED} \
      --output_prefix exp_${T}_seed${SEED}
      
    echo "========================================"
    echo "Finished: treatment=${T}, seed=${SEED}"
    echo "========================================"

  done
done

echo "🎉 All experiments finished."
