#!/bin/bash

TREATMENTS=(medium)
SEEDS=(0 1 2 3 4 5 6 7 8 9)
SIGMAS=(0.0001 0.001 0.01 0.1)

for T in "${TREATMENTS[@]}"
do
  for SIGMA in "${SIGMAS[@]}"
  do
    for SEED in "${SEEDS[@]}"
    do
      python -m experiments.estimation_mcar \
        --missing_treatment ${T} \
        --seed ${SEED} \
        --noise_scale ${SIGMA} \
        --output_prefix exp_${T}_seed${SEED}_sigma${SIGMA}
        
      echo "========================================"
      echo "Finished: treatment=${T}, seed=${SEED}"
      echo "========================================"

    done
done
done

echo "🎉 All experiments finished."
