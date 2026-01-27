import os
import pandas as pd
import numpy as np
from scipy.io import loadmat
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm

def extract_connectivity_features(percentile=80, use_nonzero_only=True):
    """
    Extract mean connectivity values for the most predictive connections per network pair
    and create a single CSV file for mediation analyses with all network pairs as columns.
    
    Parameters:
    -----------
    percentile : int
        Percentile threshold for selecting most predictive connections (default: 80)
        Special case: If percentile=100 and use_nonzero_only=True, returns ALL non-zero weights
    use_nonzero_only : bool
        If True, calculate percentiles only from non-zero weights (default: True)
        This is useful when most weights are 0 (representing non-predictive connections)
        When percentile=100, this will filter out all zero weights completely
    """
    
    # Set up paths
    base_dir = Path(".")  # Script is in project root folder
    matrices_dir = base_dir / "matrices"
    network_pairs_dir = base_dir / "results" / "network_statistics" / "network_pairs"
    behavior_file = base_dir / "data" / "behaviour" / "behavioural_covariates_SC_225_with_cognitive.csv"

    # Create output directories
    output_dir = base_dir / "results" / "connectivity_features"
    filtered_connections_dir = output_dir / "filtered_connections"
    output_dir.mkdir(parents=True, exist_ok=True)
    filtered_connections_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "connectivity_mediation_features.csv"
    
    # Special message for percentile=100 case
    if percentile == 100 and use_nonzero_only:
        print(f"Special mode: Selecting ALL NON-ZERO weighted connections")
        print("NOTE: All connections with weight = 0 will be filtered out")
    else:
        print(f"Processing with top {percentile}% most predictive connections")
        if use_nonzero_only:
            print("NOTE: Calculating percentiles from NON-ZERO weights only")
            print("      (This is appropriate when 0 = non-predictive connection)")
    
    print(f"Base directory: {base_dir.absolute()}")
    print(f"Output directory: {output_dir}")
    print(f"Filtered connections directory: {filtered_connections_dir}")
    print("-" * 80)
    
    # Load behavioral covariates
    print(f"Loading behavioral covariates from: {behavior_file}")
    behavior_df = pd.read_csv(behavior_file)
    
    # Map Gender from 1/2 to 0/1
    print("Mapping Gender: 1→0, 2→1")
    behavior_df['Gender'] = behavior_df['Gender'].map({1: 0, 2: 1})
    
    # Get all subject files
    subject_files = sorted(glob.glob(str(matrices_dir / "subject_*.mat")))
    print(f"Found {len(subject_files)} subject files")
    
    # Get all network pair files
    network_pair_files = sorted(glob.glob(str(network_pairs_dir / "*.csv")))
    print(f"Found {len(network_pair_files)} network pair files")
    print("-" * 80)
    
    # Initialize the main design matrix with subject info and behavioral data
    design_matrix = []
    
    # Dictionary to store number of connections per network pair
    network_connections_count = {}
    network_stats = {}
    
    # Process each subject
    for i, subject_file in enumerate(subject_files):
        subject_name = Path(subject_file).stem
        subject_id = int(subject_name.split('_')[1])
        
        print(f"\nProcessing {subject_name} ({i+1}/{len(subject_files)})")
        
        # Load subject's connectivity matrix
        mat_data = loadmat(subject_file)
        
        # Find the connectivity matrix (usually the first non-metadata key)
        conn_matrix = None
        for key in mat_data.keys():
            if not key.startswith('__'):
                conn_matrix = mat_data[key]
                break
        
        if conn_matrix is None:
            print(f"  WARNING: Could not find connectivity matrix for {subject_name}")
            continue
        
        # Get behavioral data for this subject (assuming order matches)
        if i < len(behavior_df):
            behavior_row = behavior_df.iloc[i]
            
            # Initialize subject data with behavioral covariates
            subject_data = {
                'SubjectID': subject_name,
                'Age': behavior_row['Age'],
                'Gender': behavior_row['Gender'],
                'TotalMETScore': behavior_row['TotalMETScore'],
                'F3': behavior_row['F3'],
                'IQ': behavior_row['IQ'],
                'VCI': behavior_row['VCI'],
                'PRI': behavior_row['PRI'],
                'WMI': behavior_row['WMI'],
                'PSI': behavior_row['PSI']
            }
            
            if i == 0:  # Print info for first subject as verification
                print(f"  Behavioral data:")
                print(f"    Age: {behavior_row['Age']}")
                print(f"    Gender: {behavior_row['Gender']}")
                print(f"    TotalMETScore: {behavior_row['TotalMETScore']}")
                print(f"    F3: {behavior_row['F3']}")
                print(f"    IQ: {behavior_row['IQ']}")
                print(f"    VCI: {behavior_row['VCI']}")
                print(f"    PRI: {behavior_row['PRI']}")
                print(f"    WMI: {behavior_row['WMI']}")
                print(f"    PSI: {behavior_row['PSI']}")

        else:
            print(f"  WARNING: No behavioral data for subject index {i}")
            continue
        
        # Process each network pair for this subject
        for network_pair_file in network_pair_files:
            network_pair_name = Path(network_pair_file).stem
            
            # Load network pair indices and weights
            network_df = pd.read_csv(network_pair_file)
            
            # Check if weight column exists
            if 'weight' not in network_df.columns:
                print(f"  ❌ SKIPPING {network_pair_name}: No 'weight' column found!")
                print(f"     Available columns: {list(network_df.columns)}")
                continue
            
            # Calculate the threshold for top percentile
            # MODIFIED LOGIC: Special handling for percentile=100 with use_nonzero_only
            if use_nonzero_only:
                # Get non-zero weights
                nonzero_weights = network_df[network_df['weight'] != 0]['weight']
                
                if len(nonzero_weights) == 0:
                    print(f"  ⚠️  WARNING {network_pair_name}: All weights are 0! Using all connections.")
                    weight_threshold = 0.0
                    top_connections = network_df.copy()
                elif percentile == 100:
                    # Special case: When percentile=100, select ALL non-zero weights
                    # Directly filter for non-zero weights
                    top_connections = network_df[network_df['weight'] != 0].copy()
                    weight_threshold = 0.0  # For display purposes
                else:
                    # Normal case: calculate percentile from non-zero weights
                    weight_threshold = np.percentile(nonzero_weights, 100 - percentile)
                    top_connections = network_df[network_df['weight'] > weight_threshold].copy()
            else:
                # Calculate percentile from all weights (original behavior)
                weight_threshold = np.percentile(network_df['weight'], 100 - percentile)
                top_connections = network_df[network_df['weight'] > weight_threshold].copy()
            
            n_connections = len(top_connections)
            
            # Store the number of connections for this network pair
            network_connections_count[network_pair_name] = n_connections
            
            # Store network statistics for first subject only
            if i == 0:
                n_total = len(network_df)
                n_nonzero = (network_df['weight'] != 0).sum()
                pct_nonzero = (n_nonzero / n_total) * 100
                
                network_stats[network_pair_name] = {
                    'total_connections': n_total,
                    'nonzero_weights': n_nonzero,
                    'pct_nonzero': pct_nonzero,
                    'threshold': weight_threshold,
                    'selected': n_connections
                }
                
                # Save filtered connections
                if percentile == 100 and use_nonzero_only:
                    filtered_file = filtered_connections_dir / f"{network_pair_name}_nonzero_only.csv"
                else:
                    filtered_file = filtered_connections_dir / f"{network_pair_name}_top{percentile}pct.csv"
                top_connections.to_csv(filtered_file, index=False)
                
                print(f"  {network_pair_name}:")
                print(f"    Total connections: {n_total}")
                print(f"    Non-zero weights: {n_nonzero} ({pct_nonzero:.1f}%)")
                print(f"    Threshold: {weight_threshold:.6f}")
                print(f"    Selected: {n_connections} connections")
                if percentile == 100 and use_nonzero_only:
                    print(f"    Mode: ALL NON-ZERO weights selected")
            
            # Extract connectivity values using indices
            # Note: MATLAB uses 1-based indexing, Python uses 0-based
            idx_1 = top_connections['idx_1'].values - 1  # Convert to 0-based
            idx_2 = top_connections['idx_2'].values - 1
            
            # Get connectivity values for these connections
            conn_values = []
            for i1, i2 in zip(idx_1, idx_2):
                try:
                    conn_values.append(conn_matrix[int(i1), int(i2)])
                except IndexError:
                    print(f"  WARNING: Index out of bounds for {network_pair_name}: ({i1}, {i2})")
                    continue
            
            # Calculate mean connectivity for this network pair
            if len(conn_values) > 0:
                mean_conn = np.mean(conn_values)
            else:
                mean_conn = np.nan
                print(f"  WARNING: No valid connectivity values for {network_pair_name}")
            
            # Add to subject data with a unique column name
            subject_data[f'{network_pair_name}_mean_conn'] = mean_conn
        
        design_matrix.append(subject_data)
    
    # Convert to DataFrame
    df = pd.DataFrame(design_matrix)
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    
    print("\n" + "=" * 80)
    print("Processing complete!")
    print(f"Output file: {output_file}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Print summary of connections per network pair
    print("\n" + "=" * 80)
    print("Network Statistics Summary:")
    print("-" * 80)
    print(f"{'Network Pair':<40} {'Total':<8} {'NonZero':<8} {'%NZ':<8} {'Selected':<8}")
    print("-" * 80)
    for network_name, stats in sorted(network_stats.items()):
        print(f"{network_name:<40} {stats['total_connections']:<8} "
              f"{stats['nonzero_weights']:<8} {stats['pct_nonzero']:<8.1f} "
              f"{stats['selected']:<8}")
    
    print("\n" + "=" * 80)
    if percentile == 100 and use_nonzero_only:
        print("✓ All non-zero weighted connections have been extracted")
    else:
        print(f"✓ Top {percentile}% connections have been extracted")
    print(f"✓ Results saved to: {output_file}")
    print(f"✓ Filtered connections saved to: {filtered_connections_dir}")
    

def create_partial_correlation_plots():
    """
    Create scatter plots showing partial correlations between F3 and each network pair's connectivity,
    controlling for Age and Gender.
    """
    base_dir = Path(".")
    mediation_file = base_dir / "results" / "connectivity_features" / "connectivity_mediation_features.csv"
    scatter_dir = base_dir / "results" / "connectivity_features" / "partial_correlation_plots"
    scatter_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 80)
    print("Creating partial correlation scatter plots")
    print("Controlling for: Age and Gender")
    print("-" * 80)
    
    # Load data
    df = pd.read_csv(mediation_file)
    
    # Get connectivity columns
    conn_cols = [col for col in df.columns if col.endswith('_mean_conn')]
    
    print(f"Found {len(conn_cols)} network pairs to analyze")
    print(f"Number of subjects: {len(df)}")
    
    # Prepare control variables
    X_control = df[['Age', 'Gender']].values
    X_control = sm.add_constant(X_control)  # Add intercept
    
    # Store results
    results = []
    
    # Process each network pair
    for conn_col in conn_cols:
        network_name = conn_col.replace('_mean_conn', '')
        
        # Get data
        y_f3 = df['F3'].values
        y_conn = df[conn_col].values
        
        # Remove missing values
        valid_idx = ~(np.isnan(y_f3) | np.isnan(y_conn))
        if valid_idx.sum() < 10:
            print(f"  Skipping {network_name}: insufficient valid data points")
            continue
        
        y_f3_clean = y_f3[valid_idx]
        y_conn_clean = y_conn[valid_idx]
        X_control_clean = X_control[valid_idx]
        n_subjects = len(y_f3_clean)
        
        # Normalize variables (z-score)
        y_f3_norm = stats.zscore(y_f3_clean)
        y_conn_norm = stats.zscore(y_conn_clean)
        
        # Residualize F3 and connectivity with respect to Age and Gender
        model_f3 = sm.OLS(y_f3_norm, X_control_clean).fit()
        residuals_f3 = model_f3.resid
        
        model_conn = sm.OLS(y_conn_norm, X_control_clean).fit()
        residuals_conn = model_conn.resid
        
        # Calculate partial correlation (correlation of residuals)
        r, p_value = stats.pearsonr(residuals_conn, residuals_f3)
        
        # Calculate t-statistic
        t_stat = r * np.sqrt((n_subjects - 2) / (1 - r**2))
        
        # Store results
        results.append({
            'network_pair': network_name,
            'partial_r': r,
            'p_value': p_value,
            't_statistic': t_stat,
            'n_subjects': n_subjects
        })
        
        # Create scatter plot
        plt.figure(figsize=(10, 8))
        
        # Scatter plot
        plt.scatter(residuals_conn, residuals_f3, alpha=0.6, s=50, edgecolors='black', linewidths=0.5)
        
        # Add regression line
        z = np.polyfit(residuals_conn, residuals_f3, 1)
        p_line = np.poly1d(z)
        x_range = np.linspace(residuals_conn.min(), residuals_conn.max(), 100)
        plt.plot(x_range, p_line(x_range), "r--", alpha=0.8, linewidth=2)
        
        # Labels and title
        plt.xlabel(f'{network_name} Connectivity (normalized, residualized)', fontsize=12)
        plt.ylabel('F3 Musical Training (normalized, residualized)', fontsize=12)
        plt.title(f'Partial Correlation: F3 vs {network_name}\n(controlling for Age and Gender)', 
                 fontsize=14, fontweight='bold')
        
        # Add statistics text
        stats_text = f'r = {r:.3f}\np = {p_value:.3e}\nt({n_subjects-2}) = {t_stat:.3f}\nn = {n_subjects}'
        plt.text(0.05, 0.95, stats_text, transform=plt.gca().transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontsize=11, family='monospace')
        
        # Add horizontal and vertical lines at 0
        plt.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
        plt.axvline(x=0, color='gray', linestyle='-', alpha=0.3)
        
        # Grid
        plt.grid(True, alpha=0.3)
        
        # Save figure
        output_file = scatter_dir / f"{network_name}.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Saved plot: {output_file.name}")
        print(f"  Partial correlation: r={r:.3f}, p={p_value:.3e}")
    
    # Save summary of results
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('p_value')
    results_file = base_dir / "results" / "connectivity_features" / "partial_correlations_summary.csv"
    results_df.to_csv(results_file, index=False)
    
    print("\n" + "=" * 80)
    print("Scatter plot creation complete!")
    print(f"Plots saved to: {scatter_dir}")
    print(f"Summary saved to: {results_file}")
    print(f"\nTop 5 significant correlations:")
    print(results_df.head()[['network_pair', 'partial_r', 'p_value']].to_string(index=False))
    
    # Create a summary plot showing all correlations
    if len(results_df) > 0:
        plt.figure(figsize=(12, 8))
        
        # Sort by correlation value for better visualization
        results_df_sorted = results_df.sort_values('partial_r')
        
        # Create bar plot
        colors = ['red' if p < 0.05 else 'gray' for p in results_df_sorted['p_value']]
        bars = plt.barh(range(len(results_df_sorted)), results_df_sorted['partial_r'], color=colors)
        
        # Add network names
        plt.yticks(range(len(results_df_sorted)), results_df_sorted['network_pair'])
        plt.xlabel('Partial Correlation (r)', fontsize=12)
        plt.title('Partial Correlations: F3 vs Network Connectivity\n(controlling for Age and Gender)', 
                 fontsize=14, fontweight='bold')
        
        # Add vertical line at 0
        plt.axvline(x=0, color='black', linestyle='-', alpha=0.5)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='red', label='p < 0.05'),
                          Patch(facecolor='gray', label='p ≥ 0.05')]
        plt.legend(handles=legend_elements, loc='best')
        
        # Adjust layout
        plt.tight_layout()
        
        # Save summary plot
        summary_plot_file = base_dir / "results" / "connectivity_features" / "partial_correlations_summary.png"
        plt.savefig(summary_plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nSummary plot saved to: {summary_plot_file}")


def verify_mediation_features():
    """
    Verify that the connectivity mediation features were created correctly
    """
    mediation_file = Path(".") / "results" / "connectivity_features" / "connectivity_mediation_features.csv"
    filtered_dir = Path(".") / "results" / "connectivity_features" / "filtered_connections"
    
    if not mediation_file.exists():
        print("No mediation features file found. Run extract_connectivity_features() first.")
        return
    
    print("\nVerifying connectivity mediation features:")
    print("-" * 80)
    
    df = pd.read_csv(mediation_file)
    
    print(f"Main file: {mediation_file}")
    print(f"Shape: {df.shape}")
    print(f"Missing values per column:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("  No missing values!")
    
    # Check filtered connections
    if filtered_dir.exists():
        filtered_files = sorted(glob.glob(str(filtered_dir / "*.csv")))
        print(f"\nFiltered connection files: {len(filtered_files)}")
        
        # Show a few examples
        print("\nExample filtered connection files:")
        for file in filtered_files[:5]:
            df_filt = pd.read_csv(file)
            print(f"  - {Path(file).name}: {len(df_filt)} connections")
    
    # Show basic statistics for behavioral covariates
    print(f"\nBehavioral covariates summary:")
    behavioral_cols = ['Age', 'Gender', 'TotalMETScore', 'F3', 'IQ', 'VCI', 'PRI', 'WMI', 'PSI']
    available_cols = [col for col in behavioral_cols if col in df.columns]
    print(df[available_cols].describe())
    
    # Show connectivity columns statistics
    conn_cols = [col for col in df.columns if col.endswith('_mean_conn')]
    print(f"\nConnectivity columns summary ({len(conn_cols)} network pairs):")
    print(df[conn_cols].describe().T.head())
    
    # Show first few rows
    print(f"\nFirst 5 subjects (showing first few columns):")
    display_cols = ['SubjectID', 'Age', 'Gender', 'TotalMETScore', 'F3'] + conn_cols[:3]
    display_cols = [col for col in display_cols if col in df.columns]
    print(df[display_cols].head().to_string(index=False))


def compare_percentiles(percentiles=[70, 80, 90]):
    """
    Compare how different percentile thresholds affect the number of connections
    """
    network_pairs_dir = Path(".") / "Results" / "F3_network_assignment_analysis" / "network_pairs"
    network_pair_files = sorted(glob.glob(str(network_pairs_dir / "*.csv")))
    
    print("\nComparing connection counts across different percentiles:")
    print("-" * 80)
    
    results = {}
    
    for network_pair_file in network_pair_files[:5]:  # Show first 5 as examples
        network_name = Path(network_pair_file).stem
        network_df = pd.read_csv(network_pair_file)
        
        if 'weight' not in network_df.columns:
            print(f"Skipping {network_name}: No 'weight' column")
            continue
        
        results[network_name] = {}
        
        # Get non-zero weights for percentile calculation
        nonzero_weights = network_df[network_df['weight'] != 0]['weight']
        
        for pct in percentiles:
            if len(nonzero_weights) > 0:
                weight_threshold = np.percentile(nonzero_weights, 100 - pct)
                n_connections = len(network_df[network_df['weight'] >= weight_threshold])
            else:
                weight_threshold = 0.0
                n_connections = len(network_df)
            results[network_name][pct] = n_connections
    
    # Display results
    print(f"Network Pair" + "".join([f" | Top {p}%" for p in percentiles]))
    print("-" * 80)
    for network, counts in results.items():
        print(f"{network[:30]:<30}" + "".join([f" | {counts[p]:>6}" for p in percentiles]))


if __name__ == "__main__":
    # Run the main processing function
    # SPECIAL MODE: percentile=100 with use_nonzero_only=True will return ALL non-zero weights
    # This filters out all connections with weight=0 completely
    extract_connectivity_features(percentile=100, use_nonzero_only=True)
    
    # Create partial correlation scatter plots
    #create_partial_correlation_plots()
    
    # Verify the results
    verify_mediation_features()