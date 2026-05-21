import argparse
import numpy as np
from src.utils.snn import SyntheticNearestNeighbors 
from src.utils.msnn import MixedSyntheticNearestNeighbors 
from src.utils.generate_synthetic_multitreat_data import *
from src.utils.save_results import *

def main(args):
    if args.seed is not None:
        np.random.seed(args.seed)

    # ----------------------------
    # model parameters
    # ----------------------------
    m = args.m
    n = args.n
    r = args.r
    n_neighbors = args.n_neighbors
    noise_scale = args.noise_scale
    perturbation_scale = args.perturbation_scale

    treatment_level_scale_dict = args.treatment_level_scale_dict
    prob_dict = args.prob_dict

    # if there is no "not_observed" treatment level, add it
    if "not_observed" not in treatment_level_scale_dict:
        treatment_level_scale_dict["not_observed"] = np.nan
        prob_dict["not_observed"] = 0.0

    missing_treatment = args.missing_treatment

    # ----------------------------
    # generate data
    # ----------------------------
    A, U, V, E = signal_matrix_row_perturbation(
        m, n, r,
        treatment_level_scale_dict,
        noise_scale=noise_scale, 
        perturbation_scale=perturbation_scale
    )
    treatment_mask_A = treatment_mask_mcar(m, n, prob_dict)
    X = observed_data(A, E, treatment_mask_A)
    print("X: ", X)
    print("Mask: ", treatment_mask_A)
    # calculate the number for each treatment level in treatment_mask_A. 
    # then: write into files
    # output_dir = "outputs/result_syn/MCAR_perturbation"
    output_dir = f"outputs/result_syn/MCAR_perturbation_scale_{perturbation_scale}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    output_path = os.path.join(output_dir, f"proportion_seed_{args.seed}.txt")
    with open(output_path, "w") as f:
        for treatment_level in treatment_level_scale_dict:
            count = np.sum(treatment_mask_A == treatment_level)
            proportion = np.mean(treatment_mask_A == treatment_level)
            output_str = f"Number of {treatment_level}: {count}, Proportion: {proportion:.2%}"
            print(output_str)
            f.write(output_str + "\n")

    # ----------------------------
    # determine test set
    # ----------------------------
    if args.target_row is not None and args.target_col is not None:
        test_set = [[args.target_row, args.target_col]]
    else:
        # estimate all entries 
        test_set = np.array([[i, j] for i in range(m) for j in range(n)])
    print("Test set: ", test_set)

    # ----------------------------
    # SNN
    # ----------------------------
    X_snn_data = transform_to_snn_data(X, treatment_mask_A, missing_treatment)

    snn = SyntheticNearestNeighbors(
        n_neighbors=n_neighbors,
        weights="distance",
        verbose=False
    )
    print("X: ", X_snn_data)
    print("Fitting SNN: ...")

    X_snn_hat = snn.fit_transform(X_snn_data, test_set=test_set)
    
    snn_preds = np.array([X_snn_hat[i, j] for i, j in test_set])
    snn_gt = np.array([A[missing_treatment][i, j] for i, j in test_set])

    snn_errors = compute_errors(snn_preds, snn_gt, snn.feasible[test_set[:, 0], test_set[:, 1]], treatment_level_scale_dict[missing_treatment])

    save_results_synthetic(
        filename=f"{args.output_prefix}_snn.txt",
        method_name="SNN",
        scale=treatment_level_scale_dict[missing_treatment],
        indices=test_set,
        pred_vals=snn_preds,
        gt_vals=snn_gt,
        errors=snn_errors,
        feasible_mask=snn.feasible,
        dir_name=output_dir
    )

    # ----------------------------
    # MSNN
    # ----------------------------
    msnn = MixedSyntheticNearestNeighbors(
        n_neighbors=n_neighbors,
        weights="distance",
        verbose=False,
        treatment_mask=treatment_mask_A,
        treatment_level_scale_dict=treatment_level_scale_dict,
        missing_treatment=missing_treatment
    )

    print("Fitting MSNN: ...")

    X_msnn_hat = msnn.fit_transform(X, test_set=test_set)

    msnn_preds = np.array([X_msnn_hat[i, j] for i, j in test_set])
    msnn_gt = snn_gt.copy()

    msnn_errors = compute_errors(msnn_preds, msnn_gt, msnn.feasible[test_set[:, 0], test_set[:, 1]], treatment_level_scale_dict[missing_treatment])

    save_results_synthetic(
        filename=f"{args.output_prefix}_msnn.txt",
        method_name="MSNN",
        scale=treatment_level_scale_dict[missing_treatment],
        indices=test_set,
        pred_vals=msnn_preds,
        gt_vals=msnn_gt,
        errors=msnn_errors,
        feasible_mask=msnn.feasible,
        dir_name=output_dir
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--missing_treatment", type=str, required=True)
    parser.add_argument("--target_row", type=int, default=None)
    parser.add_argument("--target_col", type=int, default=None)

    parser.add_argument("--m", type=int, default=300)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--r", type=int, default=3)
    parser.add_argument("--n_neighbors", type=int, default=1)
    parser.add_argument("--noise_scale", type=float, default=0.001)
    parser.add_argument("--perturbation_scale", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--treatment_level_scale_dict", type=dict, default={
        "not_observed": np.nan,
        "low": 1,
        "medium": 5,
        "high": 25,
        "very_high": 625,
    })
    parser.add_argument("--prob_dict", type=dict, default={
        "not_observed": 0.115,
        "low": 0.01,
        "medium": 0.025,
        "high": 0.05,
        "very_high": 0.8,
    })

    parser.add_argument("--output_prefix", type=str, default="result")

    args = parser.parse_args()
    main(args)