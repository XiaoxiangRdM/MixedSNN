#!/bin/bash

# PERTURBATION=(0.04 )
# PERTURBATION=(0.04 0.08)
PERTURBATION=(0.0001 0.001 0.01 0.02 0.04 0.06 0.08 0.1)
TREATMENTS=(medium)
SEEDS=(0 1 2 3 4 5 6 7 8 9)
# SEEDS=(1 2 3 4 5 6 7 8 9)

for P in "${PERTURBATION[@]}"
do
  for T in "${TREATMENTS[@]}"
  do
    for SEED in "${SEEDS[@]}"
    do
      python -m experiments.estimation_mcar_perturbation \
        --missing_treatment ${T} \
        --perturbation_scale ${P} \
        --seed ${SEED} \
        --output_prefix exp_${T}_seed${SEED}
        
      echo "========================================"
      echo "Finished: perturbation scale=${P}, treatment=${T}, seed=${SEED}"
      echo "========================================"

    done
  done
done

echo "🎉 All experiments finished."
