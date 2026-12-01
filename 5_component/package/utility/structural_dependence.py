import numpy as np

# The file structural_dependence.py contains helper functions used to 
# model how component degradation/transition probabilities depend on the states 
# of other components and disassembly effects.


def compute_affected_components(D, G):
    """
    Compute the set of affected components Ω_D(G).
    
    A component j is affected if:
    - It is being maintained (j in G), or
    - It must be removed to access a maintained component (D[i, j] == 1 for some i in G)
    
    Parameters
    ----------
    D : np.ndarray
        Disassembly matrix (n x n). D[i, j] = 1 if j must be removed to reach i.
    G : iterable of int
        Indices of components being maintained (0-based).
    
    Returns
    -------
    set
        Set of affected component indices.
    """
    omega = set()
    for j in range(D.shape[0]):
        # Check if j is being maintained
        if j in G:
            omega.add(j)
        else:
            # Check if j must be removed to access any maintained component
            for i in G:
                if D[i, j] == 1:
                    omega.add(j)
                    break
    return omega


# def compute_tau(state: np.ndarray, n_components: int, n_c_states: int, interaction_matrix: np.ndarray, alpha: float):
#     tau = np.zeros(n_components)
#     for i in range(n_components):
#         tau_temp = 0.0
#         muy = interaction_matrix[i, :]
#         for j in range(n_components):
#             tau_temp += muy[j] * (state[j] / (n_c_states - 1)) ** alpha
#         tau[i] = tau_temp

#     return tau


# def update_transition_matrix(P_0: np.ndarray, n_c_states, tau=0.0):
#     """
#     This function aims to update component's transtion matrix
#     Args:
#         P_0: original transition matrix
#         n_c_states: number of component's states
#         tau: degradation interaction factor

#     Returns: Updated transition matrix

#     """
#     P = P_0.copy()
#     for i in range(n_c_states - 1):
#         for j in range(i, n_c_states):
#             if j == i:
#                 P[i, j] = P_0[i, j] * (1.0 - tau)
#             else:
#                 if j != n_c_states - 1:
#                     delta_p = P_0[i, j] / (1.0 - P_0[i, i]) * P_0[i, i]
#                     P[i, j] = P_0[i, j] + tau * delta_p
#                 else:
#                     P[i, j] = 1.0 - np.sum(P[i, :-1])

#     return P



def update_transition_matrix(P, theta, delta_cap=np.inf,
                             p_frag=1.5, gamma_min=0.2, gamma_max=3.0):
    """
    Update a single transition matrix P -> P_tilde(G)
    to account for disassembly-induced degradation.

    Parameters
    ----------
    P : np.ndarray
        (m+1) x (m+1) baseline transition matrix.
        The last state (index m) is assumed absorbing (failure).
    theta : float
        Severity factor θ in [0, 1] for disassembly impact.
    delta_cap : float, optional
        Cap δ̄ for each row. Default = no cap.
    p_frag : float, optional
        Exponent p in fragility f(s) = (s / (m-1))^p.
        Can be a scalar or component-specific value.
    gamma_min, gamma_max : float, optional
        Bounds for γ(s) slope in the softmax.
        Can be scalars or component-specific values.

    Returns
    -------
    P_tilde : np.ndarray
        Updated transition matrix.
    """

    P_tilde = P.copy().astype(float)
    m = P.shape[0] - 1  # last state is absorbing

    # For each non-failed state s
    for s in range(m):
        p_ss = P_tilde[s, s]
        if p_ss <= 0:
            continue

        # Compute how much mass to shift from diagonal
        delta = theta * min(p_ss, delta_cap)
        if delta <= 0:
            continue

        # Fragility and γ(s)
        f = (s / (m - 1)) ** p_frag if m > 1 else 0.0
        gamma = gamma_min + (gamma_max - gamma_min) * f

        # Softmax weights for jumps to higher states
        hs = np.arange(1, m - s + 1)
        logits = gamma * hs
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= w.sum()

        # Update transitions
        P_tilde[s, s] -= delta
        for weight, h in zip(w, hs):
            P_tilde[s, s + h] += delta * weight

    return P_tilde