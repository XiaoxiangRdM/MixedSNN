import numpy as np
import os

def compute_errors(pred, gt, feasible_mask, scale):
    mask = (feasible_mask == True)
    pred = pred[mask]
    gt = gt[mask]
    diff = pred - gt
    if len(diff) == 0:
        return {"L1": np.nan, "L2": np.nan, "Linf": np.nan, "num_feasible": 0}
    return {
        "L1": np.linalg.norm(diff, ord=1),
        "L2": np.linalg.norm(diff, ord=2),
        "Linf": np.linalg.norm(diff, ord=np.inf), 
        "meanabs": np.mean(np.abs(diff)),
        "L1_normalized": np.linalg.norm(diff, ord=1) / scale,
        "L2_normalized": np.linalg.norm(diff, ord=2) / scale,
        "Linf_normalized": np.linalg.norm(diff, ord=np.inf) / scale, 
        "meanabs_normalized": np.mean(np.abs(diff)) / scale,
    }

def save_results_synthetic(
    filename,
    method_name,
    scale,
    indices,
    pred_vals,
    gt_vals,
    errors,
    feasible_mask,
    dir_name="results_synthetic"
):
    os.makedirs(dir_name, exist_ok=True)
    with open(os.path.join(dir_name, filename), "w") as f:
        f.write(f"Method: {method_name}\n")
        f.write(f"Number of entries: {len(indices)}\n\n")
        f.write("\n==== Aggregate Errors For Feasible Estimation ====\n")
        for k, v in errors.items():
            f.write(f"{k}_norm: {v:.6f}\n")
        
        num_true = np.sum(feasible_mask == True)
        num_false = np.sum(feasible_mask == False)
        denom = num_true + num_false
        if denom > 0: 
            feasible_ratio = num_true / denom
        else:
            feasible_ratio = np.nan
        f.write(
            f"Feasible ratio (True / Number of Estimation): "
            f"{feasible_ratio:.6f} ({num_true}/{denom})\n"
        )
        f.write(f"Feasible count: {num_true}\n")
        f.write(f"Infeasible count: {num_false}\n")

        f.write("\n{:<5s}{:<5s}{:<12s}{:<12s}{:<12s}{:<12s}{:<10s}\n".format(
            "row", "col", "prediction", "ground_truth", "abs_error", "normalized_abs_error", "feasible"
        ))
        for (i, j), p, g in zip(indices, pred_vals, gt_vals):
            feasible_val = feasible_mask[i, j]
            if feasible_val == True:
                feasible_str = "True"
            elif feasible_val == False:
                feasible_str = "False"
            else:
                feasible_str = "nan"
            f.write("{:<5d}{:<5d}{:<12.6f}{:<12.6f}{:<12.6f}{:<12.6f}{:<10s}\n".format(
                int(i), int(j), float(p), float(g), abs(float(p - g)), abs(float(p - g)) / scale, feasible_str
            ))