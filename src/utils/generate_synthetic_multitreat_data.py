import numpy as np

def normalize_rows(X): 
    return np.array([row/np.linalg.norm(row, 2) for row in X])

def signal_matrix(m, n, r, treatment_level_scale_dict, noise_scale=0.0):
    # user latent features: shared
    U = np.random.randn(m, r)
    U = normalize_rows(U)

    A = {}
    E = {}
    V = {}

    # item latent features: heterogeneous
    for level, scale in treatment_level_scale_dict.items():
        V_i = np.random.randn(n, r)
        V_i = normalize_rows(V_i)
        V_i = V_i * scale
        A_i = U @ V_i.T
        A[level] = A_i
        V[level] = V_i
        # E_i: each entry normal, scale noise_scale, mean 0, shape (m, n)
        E_i = np.random.normal(0, noise_scale, (m, n))
        E[level] = E_i * scale
    
    return (A, U, V, E)

def signal_matrix_row_perturbation(m, n, r, treatment_level_scale_dict, noise_scale=0.0, perturbation_scale=0.0):
    # user latent features: shared
    U_0 = np.random.randn(m, r)
    # U_0 = normalize_rows(U)

    A = {}
    E = {}
    U = {}
    V = {}

    # item latent features: heterogeneous
    for level, scale in treatment_level_scale_dict.items():
        U_i = U_0 + perturbation_scale * np.random.randn(m, r)
        U_i = normalize_rows(U_i)
        V_i = np.random.randn(n, r)
        V_i = normalize_rows(V_i)
        V_i = V_i * scale
        A_i = U_i @ V_i.T
        A[level] = A_i
        U[level] = U_i
        V[level] = V_i
        # E_i: each entry normal, scale noise_scale, mean 0, shape (m, n)
        E_i = np.random.normal(0, noise_scale, (m, n))
        E[level] = E_i * scale
    
    return (A, U, V, E)

def signal_matrix_positive(m, n, r, treatment_level_scale_dict, noise_scale=0.0):
    # U, V: positive values
    # user latent features: shared
    U = np.random.randn(m, r)
    U = normalize_rows(U)
    U = np.abs(U)

    A = {}
    E = {}
    V = {}

    # item latent features: heterogeneous
    for level, scale in treatment_level_scale_dict.items():
        V_i = np.random.randn(n, r)
        V_i = normalize_rows(V_i)
        V_i = np.abs(V_i)
        V_i = V_i * scale
        A_i = U @ V_i.T
        A[level] = A_i
        V[level] = V_i
        # E_i: each entry normal, scale noise_scale, mean 0, shape (m, n)
        E_i = np.random.normal(0, noise_scale, (m, n))
        E[level] = E_i * scale

    return (A, U, V, E)

def treatment_mask_mcar(m, n, prob_dict):
    prob_sum = sum(prob_dict.values())
    if not np.isclose(prob_sum, 1, atol=1e-5):
        raise ValueError("sum of probabilities must be 1")
    
    levels = list(prob_dict.keys())
    probs = list(prob_dict.values())

    # categorical sampling
    random_matrix = np.random.rand(m, n)
    cum_probs = np.cumsum(probs)
    mask_matrix = np.empty((m, n), dtype=object)

    for i in range(len(levels)):
        if i == 0:
            condition = random_matrix <= cum_probs[i]
        else:
            condition = (random_matrix > cum_probs[i-1]) & (random_matrix <= cum_probs[i])
        
        mask_matrix[condition] = levels[i]
    return mask_matrix

def treatment_mask_mnar(m, n, A, lam):
    levels = np.array([k for k in A.keys() if k != "not_observed"], dtype=object)
    A_stack = np.stack([A[d] for d in levels], axis=0)

    # softmax with numerical stability
    z = lam * A_stack
    z -= np.max(z, axis=0, keepdims=True)
    exp_z = np.exp(z)
    probs = exp_z / np.sum(exp_z, axis=0, keepdims=True)

    # categorical sampling
    random_matrix = np.random.rand(m, n)
    cum_probs = np.cumsum(probs, axis=0)

    idx = np.sum(random_matrix[None, :, :] > cum_probs, axis=0)
    mask_matrix = levels[idx]

    return mask_matrix

def observed_data(A, E, treatment_mask):
    # for each entry, if its treatment is not "not_observed", then we fill it with A[treatment]; 
    # otherwise, we fill it with np.nan
    conditions = []
    values = []
    for level, A_level in A.items():
        if level != "not_observed":
            conditions.append(treatment_mask == level)
            values.append(A_level + E[level])
    
    X = np.select(conditions, values, default=np.nan)
    # add noise
    # noise: gaussian noise with mean 0 and standard deviation noise_scale*
    return X


def transform_to_snn_data(X, treatment_mask, missing_treatment):
    # mask all X entries not corresponding to missing_treatment 
    X_snn = X.copy()
    X_snn[treatment_mask != missing_treatment] = np.nan
    return X_snn