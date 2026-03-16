import pandas as pd
import numpy as np
from itertools import combinations

# ==========================================
#  PRIVACY BUDGET 
# ==========================================
C = 5
EPSILON_TOTAL = 2.0 # 1- 10
EPSILON_QUERY = 0.5
EPSILON_REMAIN = EPSILON_TOTAL - EPSILON_QUERY  # = 1.5
#   Total cost of all three fields = 0.5+0.8+0.4 = 1.7 > 1.5,
#   so the Knapsack can no longer afford all three simultaneously — it must
#   now make a genuine trade-off, which is exactly the behaviour the
#   optimisation layer is designed to demonstrate.
COSTS = {
    'tau_noise': 0.5,   # noise scale = C / 0.5 = 10.0
    'tau_sens':  0.8,   # noise scale = C / 0.8 =  6.25 
    'tau_count': 0.4,   # noise scale = 1 / 0.4 =  2.5
}

# ==========================================
# DATA PROCESSING
# Returns:
# For each spatial cell in 10X10 grid: 
#   The # of taxis appeared & total how many times each taxi pinged
# ==========================================
def preprocess_data(filepath, grid_size = 10):
    """Loads the dataset and maps GPS coordinates to a 2D spatial grid."""
    print("Loading data...")
    df = pd.read_csv(filepath, sep=';', names=['taxi_id', 'timestamp', 'point'])
    df[['lat', 'lon']] = (
        df['point'].str.extract(r'POINT\(([\d\.]+) ([\d\.]+)\)').astype(float)
    )
    df['cell_x'] = pd.cut(df['lon'], bins=grid_size, labels=False)
    df['cell_y'] = pd.cut(df['lat'], bins=grid_size, labels=False)
    counts = df.groupby(['cell_x', 'cell_y', 'taxi_id']).size().reset_index(name='pings')
    return counts

# ==========================================
# BASE MECHANISM M(X)
# Returns: 
#   true query: f(X), 
#   Base DP: Y
#   Laplachian: true noise
# ==========================================
def run_base_mechanism(cell_data):
    """
    Y = f(X) + Lap(C / epsilon_query)
    Delta_f = C  (sensitivity of the clipped sum).
    """
    clipped_pings = cell_data['pings'].clip(upper=C) # clip each taxi's pings to max C = 5
    
    f_X = clipped_pings.sum()
    # Taxi 156 pinged in cell (1,4) → 12 times → clipped to 5
    # Taxi 203 pinged in cell (1,4) → 3 times → stays 3
    # Taxi 411 pinged in cell (1,4) → 7 times → clipped to 5
    # f_X = 5 + 3 + 5 = 13
    true_noise = np.random.laplace(0, C / EPSILON_QUERY)
    Y = f_X + true_noise
    return f_X, Y, true_noise


# ==========================================
# PROVENANCE MECHANISMS K(X, Y)
# ==========================================
def generate_provenance(cell_data, f_X, Y, true_noise):
    """
    tau_noise : K_noise(X,Y) = (Y - f(X)) + Lap(C / ep_noise)
    tau_sens  : K_sens(X)    = (max(X)-min(X)) + Lap(C / ep_sens)
    tau_count : K_count(X)   = Count(x_i > C)  + Lap(1 / ep_count)
    """
    traces = {}

    traces['tau_noise'] = true_noise + np.random.laplace(0, C / COSTS['tau_noise'])

    pings = cell_data['pings']
    sens_X = (pings.max() - pings.min()) if len(pings) > 1 else 0.0
    traces['tau_sens'] = sens_X + np.random.laplace(0, C / COSTS['tau_sens'])

    num_clipped = (cell_data['pings'] > C).sum()
    traces['tau_count'] = num_clipped + np.random.laplace(0, 1.0 / COSTS['tau_count'])

    return traces

# ==========================================
# UTILITY CALCULATION 
# ==========================================
def calculate_utilities(cell_data, f_X, Y, traces):
    """
    U(tau_i) = Var(f(X) | Y) - Var(f(X) | Y, tau_i)       

    Uses grid-based discrete posterior inference over all plausible integer
    values of f(X) in [0, n_taxis * C].
    """

    n_taxis = len(cell_data)
    f_min = 0
    f_max = n_taxis * C

    f_grid = np.arange(f_min, f_max + 1, dtype=float)
    if len(f_grid) == 0:
        return {k: 0.0 for k in traces}, 0.0

    scale_query = C / EPSILON_QUERY  # = 10.0

    degenerate_threshold = 2.0 * scale_query   # 2 noise-scale units

    y_below_grid = Y < (f_min - degenerate_threshold)
    y_above_grid = Y > (f_max + degenerate_threshold)
    y_is_degenerate = y_below_grid or y_above_grid

    ## Before Provenance: compute posterior P(f(X) | Y) and its variance
    ## In the normal case, var_base = Var(f(X)|Y) || In the degenerate case, var_base = Var(Uniform[0, f_max])
    if y_is_degenerate:
        # Y is an extreme outlier — use a Uniform prior as the baseline.
        # This gives the honest variance reduction relative to "no information".
        # When Y is an extreme outlier, instead of using Y as evidence, the code assigns equal probability to every candidate value on the grid. 
        # E.g., For a cell with 9 taxis where f_grid = [0, 1, 2, ..., 45], every value gets probability 1/46.
        posterior_base = np.ones(len(f_grid)) / len(f_grid)
        mean_base = np.mean(f_grid)
        var_base  = np.var(f_grid)
        degenerate_flag = True
    else:
        # Normal case: Laplace likelihood on the grid
        # Laplace log-likelihood:
        log_ll_base = -np.abs(Y - f_grid) / scale_query
        # Numerical stability:
        log_ll_base -= np.max(log_ll_base)        
        # Convert to probabilities:  
        posterior_base = np.exp(log_ll_base)
        posterior_base /= posterior_base.sum()
        # Posterior mean and variance:
        mean_base = np.dot(posterior_base, f_grid)
        var_base  = np.dot(posterior_base, (f_grid - mean_base) ** 2)
        degenerate_flag = False

    # store log_posterior_base for combined updates below
    log_posterior_base = np.log(posterior_base + 1e-300)

    utilities = {}

    # ------------------------------------------------------------------
    # Utility of tau_noise
    # ------------------------------------------------------------------
    t_n        = traces['tau_noise']
    scale_eps  = C / COSTS['tau_noise']
    log_ll_noise = -np.abs(t_n - (Y - f_grid)) / scale_eps
    log_post = log_posterior_base + log_ll_noise
    log_post -= np.max(log_post)
    post = np.exp(log_post); post /= post.sum()
    mean_ = np.dot(post, f_grid)
    var_  = np.dot(post, (f_grid - mean_) ** 2)
    utilities['tau_noise'] = max(0.0, var_base - var_)

    # ------------------------------------------------------------------
    # Utility of tau_sens
    # ------------------------------------------------------------------
    t_s       = traces['tau_sens']
    scale_s   = C / COSTS['tau_sens']          
    if n_taxis > 1:
        # E[max-min | sum=v]: approximate spread of n_taxis values each ≈ v/n
        expected_sens = np.clip(f_grid / n_taxis, 0, C) * (1.0 - 1.0 / n_taxis)
    else:
        expected_sens = np.zeros_like(f_grid)
    log_ll_sens = -np.abs(t_s - expected_sens) / scale_s
    log_post = log_posterior_base + log_ll_sens
    log_post -= np.max(log_post)
    post = np.exp(log_post); post /= post.sum()
    mean_ = np.dot(post, f_grid)
    var_  = np.dot(post, (f_grid - mean_) ** 2)
    utilities['tau_sens'] = max(0.0, var_base - var_)

    # ------------------------------------------------------------------
    # Utility of tau_count
    # ------------------------------------------------------------------
    t_c         = traces['tau_count']
    scale_c     = 1.0 / COSTS['tau_count']       # = 2.5

    avg_ping    = f_grid / max(n_taxis, 1)        # ∈ [0, C]
    frac_clipped = np.clip(avg_ping / C, 0.0, 1.0) ** 2   # quadratic, ∈ [0,1]
    expected_clip = n_taxis * frac_clipped         # ∈ [0, n_taxis], varies with f

    log_ll_count = -np.abs(t_c - expected_clip) / scale_c
    log_post = log_posterior_base + log_ll_count
    log_post -= np.max(log_post)
    post = np.exp(log_post); post /= post.sum()
    mean_ = np.dot(post, f_grid)
    var_  = np.dot(post, (f_grid - mean_) ** 2)
    utilities['tau_count'] = max(0.0, var_base - var_)

    return utilities, var_base, degenerate_flag


# ==========================================
# KNAPSACK OPTIMISATION
# ==========================================
def knapsack_optimize(utilities, costs, budget):
    """
    Maximise  Σ U(tau_i)
    subject to Σ Gamma_i ≤ epsilon_remain
    """
    best_utility = -1.0
    best_subset  = []
    fields = list(utilities.keys())

    for r in range(1, len(fields) + 1):
        for subset in combinations(fields, r):
            total_cost = sum(costs[f] for f in subset)
            if total_cost <= budget:
                total_util = sum(utilities[f] for f in subset)
                if total_util > best_utility:
                    best_utility = total_util
                    best_subset  = list(subset)

    return best_subset, best_utility


# ==========================================
# 7. MAIN PIPELINE
# ==========================================
def main():
    filepath  = 'rome_taxi_small.csv'
    grid_data = preprocess_data(filepath, grid_size=10)

    print(f"Total Budget  (epsilon_total)  : {EPSILON_TOTAL}")
    print(f"Query Budget  (epsilon_query)  : {EPSILON_QUERY}")
    print(f"Provenance Budget (ep_remain)  : {EPSILON_REMAIN}")
    print(f"Field costs   (Gamma_i)        : {COSTS}")
    """
    print(f"Max affordable subset cost     : "
          f"{max(sum(COSTS[f] for f in s) for r in range(1,4) for s in combinations(COSTS,r) if sum(COSTS[f] for f in s)<=EPSILON_REMAIN):.2f}\n")
    """
    # Gets the first 5 unique cells that appear in the dataset
    target_cells = grid_data[['cell_x', 'cell_y']].drop_duplicates().head(5)
    # Iterates over the 5 selected cells and runs the entire DP + Provenance + Knapsack pipeline for each cell independently.
    for _, row in target_cells.iterrows():
        cx, cy    = row['cell_x'], row['cell_y']
        cell_data = grid_data[(grid_data['cell_x'] == cx) & (grid_data['cell_y'] == cy)]

        print(f"=== Grid Cell ({cx}, {cy}) | {len(cell_data)} taxis ===")
        # get f(X), Y, and true noise (Laplace) from the base mechanism
        f_X, Y, true_noise = run_base_mechanism(cell_data)
        # generate three provenance traces (tau_noise, tau_sens, tau_count) from K(X,Y)
        traces             = generate_provenance(cell_data, f_X, Y, true_noise)
        # Compute how much each trace reduces posterior variance
        utilities, var_base, degenerate = calculate_utilities(cell_data, f_X, Y, traces)
        # Knapsack optimisation to select the best subset of fields under the remaining budget
        selected, total_u  = knapsack_optimize(utilities, COSTS, EPSILON_REMAIN)
        selected_cost      = sum(COSTS[f] for f in selected)

        print(f"  True f(X)          : {f_X}")
        print(f"  DP Output Y        : {Y:.3f}")
        print(f"  True noise (Laplace)        : {true_noise:.3f}")
        if degenerate:
            scale_q = C / EPSILON_QUERY
            print(f"  *** DEGENERATE: Y is >{2*scale_q:.0f} units outside [0,{len(cell_data)*C}]."
                  f" Baseline switched to Uniform prior. ***")
        print(f"  Var baseline       : {var_base:.4f}  "
              f"({'Uniform prior' if degenerate else 'Posterior Var(f|Y)'})")
        print(f"  Utilities U(tau_i) : { {k: round(float(v), 4) for k, v in utilities.items()} }")
        print(f"  Knapsack selected  : {selected}")
        print(f"  Total cost         : {selected_cost:.2f} <= {EPSILON_REMAIN} ✓")
        print(f"  Total utility      : {total_u:.4f}")
        print(f"  Traces released    : { {f: round(float(traces[f]), 3) for f in selected} }")
        print("-" * 60)

if __name__ == "__main__":
    main()