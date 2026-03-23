import random

import pandas as pd
import numpy as np
import time
from itertools import combinations

# ==========================================
#  PRIVACY BUDGET 
# ==========================================
C = 5
EPSILON_TOTAL = 1.5 # 1- 10
EPSILON_QUERY = 0.5
EPSILON_REMAIN = EPSILON_TOTAL - EPSILON_QUERY  # = 1.5
#   Total cost of all three fields = 0.5+0.8+0.4 = 1.7 > 1.5,
#   so the Knapsack can no longer afford all three simultaneously — it must
#   now make a genuine trade-off, which is exactly the behaviour the
#   optimisation layer is designed to demonstrate.
COSTS = {
    'tau_noise': 0.8,   
    'tau_sens':  0.6,   
    'tau_count': 0.4,  
    'tau_group_count': 0.3,
    'tau_row_contrib': 0.6,
    'tau_agg_comp':    0.0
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
    # Calculate total pings per cell for regional classification
    cell_totals = counts.groupby(['cell_x', 'cell_y'])['pings'].sum().reset_index(name='total_pings')
    # Define thresholds (Top 20% = Urban, Middle 40-80% = Suburban, Bottom 40% = Rural)
    p80 = cell_totals['total_pings'].quantile(0.80)
    p40 = cell_totals['total_pings'].quantile(0.40)

    def classify_region(pings):
        if pings >= p80: return 'Urban'
        elif pings >= p40: return 'Suburban'
        else: return 'Rural'
        
    cell_totals['region'] = cell_totals['total_pings'].apply(classify_region)
    counts = counts.merge(cell_totals[['cell_x', 'cell_y', 'region']], on=['cell_x', 'cell_y'])
    return counts, cell_totals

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
    pings = cell_data['pings']
    n_taxis = len(cell_data) # Number of unique taxis in this cell

    traces['tau_noise'] = true_noise + np.random.laplace(0, C / COSTS['tau_noise'])

    sens_X = (pings.max() - pings.min()) if len(pings) > 1 else 0.0
    traces['tau_sens'] = sens_X + np.random.laplace(0, C / COSTS['tau_sens'])

    num_clipped = (cell_data['pings'] > C).sum()
    traces['tau_count'] = num_clipped + np.random.laplace(0, 1.0 / COSTS['tau_count'])

    # New Fields from Table
    # Intermediate Group Count (Sensitivity = 1)
    traces['tau_group_count'] = n_taxis + np.random.laplace(0, 1.0 / COSTS['tau_group_count'])
    # Row Contribution (Sensitivity = C)
    traces['tau_row_contrib'] = pings.max() + np.random.laplace(0, C / COSTS['tau_row_contrib'])
    # Aggregate Computation (Sensitivity = C)
    traces['tau_agg_comp'] = f"Sum(Clip(pings, {C}))"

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

    # ------------------------------------------------------------------
    # Utility tau_group_count
    # ------------------------------------------------------------------
    # Estimate: if the sum is f_grid, how many unique taxis do we expect?
    # We approximate by dividing the grid sum by the average ping rate of the cell.
    avg_ping_est = max(1.0, Y / max(n_taxis, 1)) 
    expected_groups = f_grid / avg_ping_est
    scale_g = 1.0 / COSTS['tau_group_count']
    
    log_ll_group = -np.abs(traces['tau_group_count'] - expected_groups) / scale_g
    log_post = log_posterior_base + log_ll_group
    log_post -= np.max(log_post)
    post = np.exp(log_post); post /= post.sum()
    mean_ = np.dot(post, f_grid)
    var_  = np.dot(post, (f_grid - mean_) ** 2)
    utilities['tau_group_count'] = max(0.0, var_base - var_)

    # ------------------------------------------------------------------
    # Utility tau_row_contrib
    # ------------------------------------------------------------------
    # Estimate: what is the expected max ping if the sum is f_grid?
    # If the sum is small, the max is bounded by the sum. If the sum is large, the max hits C.
    expected_max = np.clip(f_grid, 0, C) 
    scale_r = C / COSTS['tau_row_contrib']
    
    log_ll_row = -np.abs(traces['tau_row_contrib'] - expected_max) / scale_r
    log_post = log_posterior_base + log_ll_row
    log_post -= np.max(log_post)
    post = np.exp(log_post); post /= post.sum()
    mean_ = np.dot(post, f_grid)
    var_  = np.dot(post, (f_grid - mean_) ** 2)
    utilities['tau_row_contrib'] = max(0.0, var_base - var_)

    # ------------------------------------------------------------------
    # Utility tau_agg_comp
    # ------------------------------------------------------------------
    # This remains free config metadata (cost = 0.0). We assign a micro-utility 
    # so the knapsack picks it up without altering the empirical scores.
    utilities['tau_agg_comp'] = 0.001

    return utilities, var_base, degenerate_flag


# ==========================================
# KNAPSACK OPTIMISATION
# ==========================================
def knapsack_optimize(utilities, costs, budget, scale_factor=100):
    """
    Optimal 0-1 Knapsack using Dynamic Programming.
    Time Complexity: O(n * W) where W is the scaled budget.
    """
    fields = list(utilities.keys())
    n = len(fields)
    
    # 1. Scale continuous epsilon floats to integers for the DP table
    W = int(budget * scale_factor)
    wt = [int(costs[f] * scale_factor) for f in fields]
    val = [utilities[f] for f in fields]
    
    # 2. Initialize DP table: dp[item_index][current_budget]
    dp = [[0.0 for _ in range(W + 1)] for _ in range(n + 1)]
    
    # 3. Build the DP table
    for i in range(1, n + 1):
        for w in range(W + 1):
            if wt[i-1] <= w:
                # Max of (including the item) OR (excluding the item)
                dp[i][w] = max(val[i-1] + dp[i-1][w - wt[i-1]], dp[i-1][w])
            else:
                dp[i][w] = dp[i-1][w]
                
    # 4. Traceback to find which specific fields were selected
    best_u = dp[n][W]
    best_subset = []
    w = W
    for i in range(n, 0, -1):
        # If the value comes from the row above, item was NOT included
        if dp[i][w] != dp[i-1][w]:
            best_subset.append(fields[i-1])
            w -= wt[i-1]  # Subtract weight to trace back the remaining budget
            
    return best_subset, best_u

def baseline_greedy(utilities, costs, budget):
    """Sorts by highest utility first, adding until budget runs out."""
    sorted_fields = sorted(utilities.keys(), key=lambda k: utilities[k], reverse=True)
    selected, current_cost, total_u = [], 0.0, 0.0
    for f in sorted_fields:
        if current_cost + costs[f] <= budget:
            selected.append(f)
            current_cost += costs[f]
            total_u += utilities[f]
    return selected, total_u

def baseline_random(utilities, costs, budget, trials=10):
    """Shuffles fields randomly, adding until budget runs out. Averages over N trials."""
    fields = list(utilities.keys())
    avg_u = 0.0
    for _ in range(trials):
        random.shuffle(fields)
        current_cost, trial_u = 0.0, 0.0
        for f in fields:
            if current_cost + costs[f] <= budget:
                current_cost += costs[f]
                trial_u += utilities[f]
        avg_u += trial_u
    return avg_u / trials # Return average utility across trials

def run_budget_sweep(grid_data, cell_totals, costs):
    """
    Tests the algorithms across a range of available privacy budgets
    to generate data for the Trade-off Line Graph.
    """
    print("\nRunning budget sweep for Privacy vs. Utility trade-off...")
    budgets_to_test = [0.5, 0.8, 1.0, 1.3, 1.5, 1.8, 2.0, 2.5]
    sweep_results = []

    for _, row in cell_totals.iterrows():
        cx, cy = row['cell_x'], row['cell_y']
        cell_data = grid_data[(grid_data['cell_x'] == cx) & (grid_data['cell_y'] == cy)]
        
        # 1. Generate base mechanisms (only need to do this once per cell)
        f_X, Y, true_noise = run_base_mechanism(cell_data)
        traces = generate_provenance(cell_data, f_X, Y, true_noise)
        utilities, _, _ = calculate_utilities(cell_data, f_X, Y, traces)
        
        # 2. Test this cell against every budget level
        for b in budgets_to_test:
            _, opt_u = knapsack_optimize(utilities, costs, b)
            _, greedy_u = baseline_greedy(utilities, costs, b)
            random_u = baseline_random(utilities, costs, b, trials=5)
            
            sweep_results.append({
                'Budget': b,
                'Knapsack': opt_u,
                'Greedy': greedy_u,
                'Random': random_u
            })

    # Average the utilities across all cells for each budget level
    df_sweep = pd.DataFrame(sweep_results)
    summary_sweep = df_sweep.groupby('Budget').mean().reset_index()
    
    # Save to a new CSV for the plotting script
    summary_sweep.to_csv('budget_sweep_results.csv', index=False)
    print("Sweep complete! Saved to 'budget_sweep_results.csv'")

# ==========================================
# SCALABILITY & RUNTIME ANALYSIS
# ==========================================
def run_scalability_test(filepath, costs, budget):
    """
    Tests computation time across increasing grid sizes to prove scalability.
    Breaks down time into Preprocessing vs. DP/Knapsack execution.
    """
    print("\n=== RUNNING SCALABILITY & RUNTIME ANALYSIS ===")
    grid_sizes = [5, 10, 15, 20]
    scale_results = []

    for g in grid_sizes:
        print(f"Testing {g}x{g} grid...")
        
        # Track Preprocessing Time
        t0 = time.time()
        grid_data, cell_totals = preprocess_data(filepath, grid_size=g)
        t_prep = time.time() - t0

        # Track DP & Optimization Time
        t1 = time.time()
        for _, row in cell_totals.iterrows():
            cx, cy = row['cell_x'], row['cell_y']
            cell_data = grid_data[(grid_data['cell_x'] == cx) & (grid_data['cell_y'] == cy)]
            
            f_X, Y, true_noise = run_base_mechanism(cell_data)
            traces = generate_provenance(cell_data, f_X, Y, true_noise)
            utilities, _, _ = calculate_utilities(cell_data, f_X, Y, traces)
            knapsack_optimize(utilities, costs, budget)
            
        t_dp = time.time() - t1

        scale_results.append({
            'Grid_Size': f"{g}x{g}",
            'Total_Cells': len(cell_totals),
            'Preprocessing_Time_sec': round(t_prep, 4),
            'DP_and_Knapsack_Time_sec': round(t_dp, 4),
            'Total_Time_sec': round(t_prep + t_dp, 4)
        })

    df_scale = pd.DataFrame(scale_results)
    df_scale.to_csv('scalability_results.csv', index=False)
    
    print("\nScalability Results:")
    print(df_scale.to_string(index=False))
    print("Saved -> 'scalability_results.csv'")

# ==========================================
# 7. MAIN PIPELINE
# ==========================================
def main():
    #filepath  = 'tax.csv'
    try:
        grid_data, cell_totals = preprocess_data('tax.csv', grid_size=10)
    except FileNotFoundError:
        print("Dataset 'tax.csv' not found. Please provide the file.")
        return
    #grid_data = preprocess_data(filepath, grid_size=10)

    results = []

    print(f"Total Budget  (epsilon_total)  : {EPSILON_TOTAL}")
    print(f"Query Budget  (epsilon_query)  : {EPSILON_QUERY}")
    print(f"Provenance Budget (ep_remain)  : {EPSILON_REMAIN}")
    print(f"Field costs   (Gamma_i)        : {COSTS}")
    """
    print(f"Max affordable subset cost     : "
          f"{max(sum(COSTS[f] for f in s) for r in range(1,4) for s in combinations(COSTS,r) if sum(COSTS[f] for f in s)<=EPSILON_REMAIN):.2f}\n")
    """
    for _, row in cell_totals.iterrows():
        cx, cy, region = row['cell_x'], row['cell_y'], row['region']
        cell_data = grid_data[(grid_data['cell_x'] == cx) & (grid_data['cell_y'] == cy)]
        
        f_X, Y, true_noise = run_base_mechanism(cell_data)
        traces = generate_provenance(cell_data, f_X, Y, true_noise)
        
        #  Unpack all THREE variables here
        utilities, var_base, degenerate = calculate_utilities(cell_data, f_X, Y, traces)
        
        # Run all three selection methods
        opt_selected, opt_u = knapsack_optimize(utilities, COSTS, EPSILON_REMAIN)
        greedy_selected, greedy_u = baseline_greedy(utilities, COSTS, EPSILON_REMAIN)
        random_u_avg = baseline_random(utilities, COSTS, EPSILON_REMAIN, trials=10)
        
        # Unconstrained Baseline (Ignores budget, buys everything)
        unconstrained_u = sum(utilities.values())

        # Track the Privacy Budget Consumed and Number of Fields for Knapsack
        opt_cost = sum(COSTS[f] for f in opt_selected)
        opt_num_fields = len(opt_selected)
        
        results.append({
            'Region': region,
            'True_Sum': f_X,
            'DP_Output': Y,
            'Var_Base': var_base,
            'Knapsack_Utility': opt_u,
            'Greedy_Utility': greedy_u,
            'Random_Utility': random_u_avg,
            'Unconstrained_Utility': unconstrained_u, # Added
            'Knapsack_Cost': opt_cost,                # Added
            'Knapsack_Fields_Count': opt_num_fields,  # Added
            'Degenerate_Outlier': int(degenerate) 
        })

    df_res = pd.DataFrame(results)
    
    # Print the aggregate comparison for Section 7
    print("\n=== BASELINE COMPARISON: AVERAGE EXPLANATORY UTILITY ===")
    
    # Updated summary to include the count of degenerate cells
    summary = df_res.groupby('Region').agg(
        Avg_True_Sum=('True_Sum', 'mean'),
        Avg_DP_Output=('DP_Output', 'mean'),
        Knapsack_Utility=('Knapsack_Utility', 'mean'),
        Greedy_Utility=('Greedy_Utility', 'mean'),
        Random_Utility=('Random_Utility', 'mean'),
        Total_Cells=('Region', 'count'),
        Extreme_Outliers=('Degenerate_Outlier', 'sum') # Count the 1s
    ).reset_index()
    
    # Format the DP output to 2 decimal places for cleaner printing
    summary['Avg_DP_Output'] = summary['Avg_DP_Output'].round(2)
    summary['Knapsack_Utility'] = summary['Knapsack_Utility'].round(2)
    summary['Greedy_Utility'] = summary['Greedy_Utility'].round(2)
    summary['Random_Utility'] = summary['Random_Utility'].round(2)
    
    print(summary.to_string(index=False))
    
    print("\n=== GLOBAL PERFORMANCE OVERALL ===")
    print(f"Optimal Knapsack : {df_res['Knapsack_Utility'].mean():.4f}")
    print(f"Greedy Baseline  : {df_res['Greedy_Utility'].mean():.4f}")
    print(f"Random Baseline  : {df_res['Random_Utility'].mean():.4f}")

    df_res.to_csv('experiment_results.csv', index=False)
    print("\nResults saved to 'experiment_results.csv'")

    # Run the budget sweep to generate data for Plot 3
    run_budget_sweep(grid_data, cell_totals, COSTS)
    
    # Run the scalability test
    run_scalability_test('tax.csv', COSTS, EPSILON_REMAIN)

if __name__ == "__main__":
    main()