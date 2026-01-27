#!/usr/bin/env python3
"""
Network Pairs Behavioral Correlations Analysis with Connection Filtering

This script processes network pair CSV files to generate partial correlations
between subject-wise mean connectivity and behavioral variables (F3, TotalMETScore, etc.),
controlling for Age, Gender, and eITV. Now includes optional filtering to use only
the strongest connections within each network pair.

Author: Generated for brain network analysis
Date: September 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import scipy.io
from scipy.stats import pearsonr, t
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

def select_strongest_connections(network_df, top_percentage=10):
    """
    Select the top X% strongest connections based on weight.
    
    Parameters:
    -----------
    network_df : pandas.DataFrame
        DataFrame with columns including 'weight', 'idx_1', 'idx_2'
    top_percentage : float
        Percentage of strongest connections to select (e.g., 10 for top 10%)
        
    Returns:
    --------
    pandas.DataFrame
        Filtered DataFrame with only the strongest connections
    float
        Threshold weight value used for filtering
    """
    if 'weight' not in network_df.columns:
        print(f"    Warning: No 'weight' column found. Using all {len(network_df)} connections.")
        return network_df, None
    
    # Calculate the threshold for top X% strongest connections
    # For top 10%, we want the 90th percentile as threshold
    percentile_threshold = 100 - top_percentage
    weight_threshold = np.percentile(network_df['weight'], percentile_threshold)
    
    # Select connections with weights >= threshold
    strongest_connections = network_df[network_df['weight'] >= weight_threshold].copy()
    
    print(f"    Filtering to top {top_percentage}% connections:")
    print(f"      - Threshold weight: {weight_threshold:.6f}")
    print(f"      - Selected {len(strongest_connections)} out of {len(network_df)} connections")
    print(f"      - Actual percentage selected: {len(strongest_connections)/len(network_df)*100:.1f}%")
    
    return strongest_connections, weight_threshold


def calculate_regression_ci_bands(x, y, alpha=0.05):
    """
    Calculate proper confidence interval bands for a regression line.
    
    Parameters:
    -----------
    x : array-like
        Independent variable (residuals)
    y : array-like
        Dependent variable (residuals)
    alpha : float
        Significance level (default 0.05 for 95% CI)
        
    Returns:
    --------
    dict
        Dictionary containing regression parameters and CI band information
    """
    x = np.array(x)
    y = np.array(y)
    n = len(x)
    
    # Fit the regression model using statsmodels for proper statistics
    X_with_const = sm.add_constant(x)
    model = sm.OLS(y, X_with_const).fit()
    
    # Get parameters
    slope = model.params[1]
    intercept = model.params[0]
    
    # Calculate residual standard error
    residuals = y - model.predict(X_with_const)
    residual_std_error = np.sqrt(np.sum(residuals**2) / (n - 2))
    
    # Mean of x
    x_mean = np.mean(x)
    
    # Sum of squared deviations
    sxx = np.sum((x - x_mean)**2)
    
    # Critical t-value
    t_critical = t.ppf(1 - alpha/2, n - 2)
    
    return {
        'slope': slope,
        'intercept': intercept,
        'residual_std_error': residual_std_error,
        'x_mean': x_mean,
        'sxx': sxx,
        't_critical': t_critical,
        'n': n,
        'model': model
    }


def get_ci_band_at_x(x_values, reg_info):
    """
    Calculate confidence interval band at specific x values.
    
    Parameters:
    -----------
    x_values : array-like
        X values where to calculate CI
    reg_info : dict
        Dictionary from calculate_regression_ci_bands()
        
    Returns:
    --------
    tuple
        (fitted_y, lower_bound, upper_bound)
    """
    x_values = np.array(x_values)
    
    # Predicted values
    fitted_y = reg_info['intercept'] + reg_info['slope'] * x_values
    
    # Standard error of the fitted values
    # SE = residual_std_error * sqrt(1/n + (x - x_mean)^2 / sxx)
    se_fit = reg_info['residual_std_error'] * np.sqrt(
        1/reg_info['n'] + (x_values - reg_info['x_mean'])**2 / reg_info['sxx']
    )
    
    # Confidence interval
    margin = reg_info['t_critical'] * se_fit
    lower_bound = fitted_y - margin
    upper_bound = fitted_y + margin
    
    return fitted_y, lower_bound, upper_bound


class NetworkBehaviorCorrelations:
    """
    Analyze partial correlations between network connectivity and behavior.
    Now includes optional connection strength filtering.
    """
    
    def __init__(self, dependent_variable='F3', connection_filter_percentage=None):
        """
        Initialize the analyzer.
        
        Parameters:
        -----------
        dependent_variable : str
            The behavioral variable to correlate with (e.g., 'F3', 'TotalMETScore')
        connection_filter_percentage : float or None
            If specified, only use the top X% strongest connections within each network pair.
            For example, 10 means use only the top 10% strongest connections.
            If None, use all connections (default behavior).
        """
        # CONFIGURATION: Change this line to use a different dependent variable
        self.dependent_variable = dependent_variable
        self.connection_filter_percentage = connection_filter_percentage
        self.behavioral_data = None
        self.subject_matrices = {}
        
        # Set up output directory name based on filtering
        if connection_filter_percentage is not None:
            dir_suffix = f"_top{connection_filter_percentage}pct"
        else:
            dir_suffix = ""

        self.output_dir = Path(f"results/network_correlations{dir_suffix}")
        self.filtered_connections_dir = self.output_dir / "filtered_connections"
        self.network_pairs_dir = Path("results/network_statistics/network_pairs")
        self.matrices_dir = Path("matrices")
        self.behavioral_path = Path("data/behaviour/behavioural_covariates.SC_225.csv")
        
        # Track which filtered connection files we've saved to avoid duplicates
        self._saved_filtered = set()
        
    def load_behavioral_data(self):
        """Load behavioral covariates data."""
        try:
            self.behavioral_data = pd.read_csv(self.behavioral_path)
            print(f"Loaded behavioral data: {self.behavioral_data.shape}")
            
            # Check required columns
            required_cols = ['Age', 'Gender', 'eITV', self.dependent_variable]
            missing_cols = [col for col in required_cols if col not in self.behavioral_data.columns]
            
            if missing_cols:
                print(f"Warning: Missing columns: {missing_cols}")
                print(f"Available columns: {list(self.behavioral_data.columns)}")
            else:
                print(f"All required behavioral columns found (including {self.dependent_variable})")
                
            return True
            
        except Exception as e:
            print(f"Error loading behavioral data: {e}")
            return False
    
    def load_subject_matrix(self, subject_file):
        """
        Load a single subject's connectivity matrix.
        
        Parameters:
        -----------
        subject_file : Path
            Path to subject .mat file
            
        Returns:
        --------
        numpy.ndarray or None
            Connectivity matrix or None if failed
        """
        try:
            mat_data = scipy.io.loadmat(subject_file)
            
            # Try common matrix variable names
            possible_keys = ['connectivity', 'matrix', 'adj_mat', 'SC', 'conn_matrix']
            matrix = None
            
            # First try keys that don't start with '__'
            available_keys = [k for k in mat_data.keys() if not k.startswith('__')]
            
            # Try to find the matrix
            for key in possible_keys:
                if key in mat_data:
                    matrix = mat_data[key]
                    break
            
            if matrix is None and available_keys:
                # Use the first available key as fallback
                matrix = mat_data[available_keys[0]]
                
            if matrix is not None:
                # Convert sparse to dense if needed
                if hasattr(matrix, 'toarray'):
                    matrix = matrix.toarray()
                return np.array(matrix)
            else:
                print(f"No suitable matrix found in {subject_file}")
                return None
                
        except Exception as e:
            print(f"Error loading {subject_file}: {e}")
            return None
    
    def calculate_mean_connectivity(self, matrix, idx_pairs):
        """
        Calculate mean connectivity for given index pairs.
        
        Parameters:
        -----------
        matrix : numpy.ndarray
            Connectivity matrix
        idx_pairs : list of tuples
            List of (idx_1, idx_2) pairs (1-based indexing)
            
        Returns:
        --------
        float
            Mean connectivity value
        """
        if matrix is None or len(idx_pairs) == 0:
            return np.nan
        
        connectivity_values = []
        
        for idx_1, idx_2 in idx_pairs:
            # Convert from 1-based to 0-based indexing
            i, j = idx_1 - 1, idx_2 - 1
            
            # Check bounds
            if (0 <= i < matrix.shape[0]) and (0 <= j < matrix.shape[1]):
                connectivity_values.append(matrix[i, j])
            else:
                print(f"Warning: Index out of bounds: ({i}, {j}) for matrix shape {matrix.shape}")
        
        return np.mean(connectivity_values) if connectivity_values else np.nan
    
    def partial_correlation_with_ci(self, x, y, covariates, alpha=0.05):
        """
        Calculate partial correlation with confidence interval.
        
        Parameters:
        -----------
        x : array-like
            First variable
        y : array-like  
            Second variable
        covariates : array-like
            Control variables
        alpha : float
            Significance level for CI (default 0.05 for 95% CI)
            
        Returns:
        --------
        dict
            Dictionary with correlation, p-value, CI, and residuals
        """
        # Remove NaN values
        valid_mask = ~(np.isnan(x) | np.isnan(y) | np.any(np.isnan(covariates), axis=1))
        
        if np.sum(valid_mask) < 10:  # Need at least 10 valid observations
            return {
                'correlation': np.nan, 'p_value': np.nan,
                'ci_lower': np.nan, 'ci_upper': np.nan,
                'residuals_x': np.array([]), 'residuals_y': np.array([]),
                'n_valid': np.sum(valid_mask)
            }
        
        x_valid = np.array(x)[valid_mask]
        y_valid = np.array(y)[valid_mask]
        cov_valid = np.array(covariates)[valid_mask]
        
        # Add constant to covariates for regression
        cov_with_const = sm.add_constant(cov_valid)
        
        # Regress x on covariates and get residuals
        model_x = sm.OLS(x_valid, cov_with_const).fit()
        residuals_x = model_x.resid
        
        # Regress y on covariates and get residuals  
        model_y = sm.OLS(y_valid, cov_with_const).fit()
        residuals_y = model_y.resid
        
        # Calculate correlation between residuals
        correlation, p_value = pearsonr(residuals_x, residuals_y)
        
        # Calculate confidence interval using Fisher's z-transformation
        n = len(residuals_x)
        if n > 3:
            z = np.arctanh(correlation)
            se_z = 1 / np.sqrt(n - 3)
            z_critical = stats.norm.ppf(1 - alpha/2)
            
            z_lower = z - z_critical * se_z
            z_upper = z + z_critical * se_z
            
            ci_lower = np.tanh(z_lower)
            ci_upper = np.tanh(z_upper)
        else:
            ci_lower, ci_upper = np.nan, np.nan
        
        return {
            'correlation': correlation,
            'p_value': p_value,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'residuals_x': residuals_x,
            'residuals_y': residuals_y,
            'n_valid': n
        }
    
    def create_correlation_plot(self, residuals_x, residuals_y, correlation, p_value, 
                               ci_lower, ci_upper, network_pair_name, n_edges, n_valid):
        """
        Create scatter plot with regression line and proper confidence interval bands.
        
        Parameters:
        -----------
        residuals_x : array
            X residuals (connectivity)
        residuals_y : array
            Y residuals (dependent variable)
        correlation : float
            Partial correlation coefficient
        p_value : float
            P-value
        ci_lower : float
            Lower confidence interval for correlation coefficient
        ci_upper : float
            Upper confidence interval for correlation coefficient
        network_pair_name : str
            Name of network pair
        n_edges : int
            Number of edges in network pair
        n_valid : int
            Number of valid subjects
            
        Returns:
        --------
        matplotlib.figure.Figure
            The created figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if len(residuals_x) == 0 or len(residuals_y) == 0:
            ax.text(0.5, 0.5, 'Insufficient data for analysis', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=16)
            ax.set_title(f'{network_pair_name}\nInsufficient Data')
            return fig
        
        # Create scatter plot
        ax.scatter(residuals_x, residuals_y, alpha=0.6, s=50, color='steelblue', 
                  edgecolors='white', linewidth=0.5, zorder=3)
        
        # Calculate regression line and CI bands
        if not np.isnan(correlation) and len(residuals_x) > 2:
            # Calculate regression statistics
            reg_info = calculate_regression_ci_bands(residuals_x, residuals_y, alpha=0.05)
            
            # Create smooth x values for plotting
            x_min, x_max = residuals_x.min(), residuals_x.max()
            x_range = x_max - x_min
            x_plot = np.linspace(x_min - 0.05*x_range, x_max + 0.05*x_range, 200)
            
            # Get fitted values and CI bands
            y_fit, y_lower, y_upper = get_ci_band_at_x(x_plot, reg_info)
            
            # Plot confidence band (behind the line)
            ax.fill_between(x_plot, y_lower, y_upper, alpha=0.2, color='red', 
                           label='95% CI (regression line)', zorder=1)
            
            # Plot regression line (on top of band)
            ax.plot(x_plot, y_fit, color='red', linewidth=2, alpha=0.8, 
                   label='Regression line', zorder=2)
        
        # Formatting
        ax.set_xlabel('Mean Connectivity (residuals after controlling for Age, Gender, eITV)', 
                     fontsize=12)
        ax.set_ylabel(f'{self.dependent_variable} (residuals)', fontsize=12)
        
        # Title with statistics
        title = f'{network_pair_name.replace("-", " – ")}'
        title += f'\nPartial r = {correlation:.3f}'
        
        if not np.isnan(p_value):
            if p_value < 0.001:
                title += f', p < 0.001'
            else:
                title += f', p = {p_value:.3f}'
        
        if not (np.isnan(ci_lower) or np.isnan(ci_upper)):
            title += f'\n95% CI for r: [{ci_lower:.3f}, {ci_upper:.3f}]'
        
        # Add filtering info to title
        if self.connection_filter_percentage is not None:
            title += f'\n{n_edges} edges (top {self.connection_filter_percentage}% strongest), N = {n_valid} subjects'
        else:
            title += f'\n{n_edges} edges, N = {n_valid} subjects'
        
        ax.set_title(title, fontsize=14, pad=20)
        
        # Add grid
        ax.grid(True, alpha=0.3, zorder=0)
        
        # Add legend if we have a regression line
        if not np.isnan(correlation):
            ax.legend(loc='best', framealpha=0.9)
        
        # Adjust layout
        plt.tight_layout()
        
        return fig
    
    def process_network_pair(self, csv_file):
        """
        Process a single network pair CSV file with optional connection filtering.
        
        Parameters:
        -----------
        csv_file : Path
            Path to network pair CSV file
            
        Returns:
        --------
        dict
            Results dictionary with correlation statistics
        """
        print(f"\nProcessing {csv_file.name}...")
        
        try:
            # Load network pair data
            pair_data = pd.read_csv(csv_file)
            original_n_edges = len(pair_data)
            print(f"  Loaded {original_n_edges} edges from {csv_file.name}")
            
            # Apply connection filtering if specified
            if self.connection_filter_percentage is not None:
                pair_data, weight_threshold = select_strongest_connections(
                    pair_data, self.connection_filter_percentage
                )
                
                # Save filtered connections (once per network pair)
                if csv_file.name not in self._saved_filtered:
                    self.filtered_connections_dir.mkdir(parents=True, exist_ok=True)
                    filtered_file = self.filtered_connections_dir / f"{csv_file.stem}_top{self.connection_filter_percentage}pct.csv"
                    pair_data.to_csv(filtered_file, index=False)
                    print(f"    Saved filtered connections: {filtered_file.name}")
                    self._saved_filtered.add(csv_file.name)
            
            # Extract index pairs
            if 'idx_1' not in pair_data.columns or 'idx_2' not in pair_data.columns:
                print(f"  Error: Missing idx_1 or idx_2 columns in {csv_file.name}")
                return None
            
            idx_pairs = list(zip(pair_data['idx_1'], pair_data['idx_2']))
            
            # Calculate subject-wise mean connectivity
            subject_connectivity = []
            valid_subjects = []
            
            for i in range(1, 226):  # subjects 001 to 225
                subject_file = self.matrices_dir / f"subject_{i:03d}.mat"
                
                if subject_file.exists():
                    matrix = self.load_subject_matrix(subject_file)
                    mean_conn = self.calculate_mean_connectivity(matrix, idx_pairs)
                    
                    if not np.isnan(mean_conn):
                        subject_connectivity.append(mean_conn)
                        valid_subjects.append(i)
                else:
                    print(f"  Warning: {subject_file} not found")
            
            if len(subject_connectivity) == 0:
                print(f"  Error: No valid connectivity data for {csv_file.name}")
                return None
            
            print(f"  Calculated connectivity for {len(subject_connectivity)} subjects")
            
            # Merge with behavioral data
            # Create subject index for behavioral data (assuming it's in order 1-225)
            behavioral_subset = self.behavioral_data.iloc[:len(subject_connectivity)].copy()
            behavioral_subset['subject_connectivity'] = subject_connectivity
            behavioral_subset['subject_id'] = valid_subjects
            
            # Extract required variables
            required_vars = ['Age', 'Gender', 'eITV', self.dependent_variable, 'subject_connectivity']
            
            # Check if all required variables are present
            missing_vars = [var for var in required_vars if var not in behavioral_subset.columns]
            if missing_vars:
                print(f"  Error: Missing variables: {missing_vars}")
                return None
            
            # Remove rows with missing data in any required variable
            complete_data = behavioral_subset[required_vars].dropna()
            
            if len(complete_data) < 10:
                print(f"  Error: Only {len(complete_data)} subjects with complete data")
                return None
            
            print(f"  Analysis with {len(complete_data)} subjects with complete data")
            
            # Recode Gender from 1/2 to 0/1 for proper regression analysis
            gender_recoded = complete_data['Gender'].copy()
            unique_gender_values = sorted(gender_recoded.unique())
            
            if set(unique_gender_values).issubset({1, 2}):
                # Convert 1,2 coding to 0,1 coding
                gender_recoded = gender_recoded - 1
                print(f"  Recoded Gender from {unique_gender_values} to [0,1]")
            elif set(unique_gender_values).issubset({0, 1}):
                print(f"  Gender already coded as [0,1]")
            else:
                print(f"  Warning: Unexpected Gender values: {unique_gender_values}")
                print(f"  Using as-is, but results may be affected")
            
            # Prepare variables for partial correlation
            connectivity = complete_data['subject_connectivity'].values
            dependent_var = complete_data[self.dependent_variable].values
            covariates = np.column_stack([
                complete_data['Age'].values,
                gender_recoded.values,
                complete_data['eITV'].values
            ])
            
            # Calculate partial correlation
            results = self.partial_correlation_with_ci(connectivity, dependent_var, covariates)
            
            # Create and save plot
            network_name = csv_file.stem  # filename without extension
            if self.connection_filter_percentage is not None:
                network_name += f"_top{self.connection_filter_percentage}pct"
            
            fig = self.create_correlation_plot(
                results['residuals_x'], results['residuals_y'],
                results['correlation'], results['p_value'],
                results['ci_lower'], results['ci_upper'],
                network_name, len(idx_pairs), results['n_valid']
            )
            
            # Save plot
            output_file = self.output_dir / f"{network_name}.pdf"
            fig.savefig(output_file, bbox_inches='tight', dpi=300)
            plt.close(fig)
            
            print(f"  Saved plot: {output_file}")
            print(f"  Results: r = {results['correlation']:.3f}, p = {results['p_value']:.3f}")
            
            # Add network info to results
            results['network_pair'] = csv_file.stem  # original network name without filtering suffix
            results['n_edges'] = len(idx_pairs)
            results['original_n_edges'] = original_n_edges
            results['csv_file'] = csv_file.name
            results['filter_percentage'] = self.connection_filter_percentage
            
            return results
            
        except Exception as e:
            print(f"  Error processing {csv_file.name}: {e}")
            return None
    
    def run_analysis(self):
        """
        Run the complete analysis for all network pairs.
        
        Returns:
        --------
        pandas.DataFrame
            Summary results for all network pairs
        """
        print("Starting Network Pairs Behavioral Correlations Analysis")
        if self.connection_filter_percentage is not None:
            print(f"Using top {self.connection_filter_percentage}% strongest connections within each network pair")
        else:
            print("Using all connections within each network pair")
        print("=" * 60)
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {self.output_dir}")
        
        # Load behavioral data
        if not self.load_behavioral_data():
            print("Failed to load behavioral data")
            return None
        
        # Check directories exist
        if not self.network_pairs_dir.exists():
            print(f"Error: Network pairs directory not found: {self.network_pairs_dir}")
            return None
            
        if not self.matrices_dir.exists():
            print(f"Error: Matrices directory not found: {self.matrices_dir}")
            return None
        
        # Find all CSV files in network pairs directory
        csv_files = list(self.network_pairs_dir.glob("*.csv"))
        
        if not csv_files:
            print(f"No CSV files found in {self.network_pairs_dir}")
            return None
        
        print(f"Found {len(csv_files)} network pair CSV files")
        
        # Process each network pair
        all_results = []
        
        for csv_file in sorted(csv_files):
            results = self.process_network_pair(csv_file)
            
            if results is not None:
                all_results.append({
                    'Network_Pair': results['network_pair'],
                    'N_Edges_Used': results['n_edges'],
                    'N_Edges_Original': results['original_n_edges'],
                    'Filter_Percentage': results['filter_percentage'],
                    'N_Subjects': results['n_valid'],
                    'Partial_Correlation': results['correlation'],
                    'P_Value': results['p_value'],
                    'CI_Lower': results['ci_lower'],
                    'CI_Upper': results['ci_upper'],
                    'CSV_File': results['csv_file']
                })
        
        # Create summary DataFrame
        if all_results:
            summary_df = pd.DataFrame(all_results)
            
            # Add significance indicators
            summary_df['Significant'] = summary_df['P_Value'] < 0.05
            summary_df['Highly_Significant'] = summary_df['P_Value'] < 0.01
            
            # Sort by absolute correlation
            summary_df['Abs_Correlation'] = summary_df['Partial_Correlation'].abs()
            summary_df = summary_df.sort_values('Abs_Correlation', ascending=False)
            
            # Create informative filename
            if self.connection_filter_percentage is not None:
                summary_filename = f'network_pairs_correlation_summary_top{self.connection_filter_percentage}pct.csv'
            else:
                summary_filename = 'network_pairs_correlation_summary_all_connections.csv'
            
            # Save summary
            summary_file = self.output_dir / summary_filename
            summary_df.to_csv(summary_file, index=False)
            print(f"\nSaved summary: {summary_file}")
            
            # Print summary statistics
            print(f"\nSUMMARY STATISTICS:")
            print(f"Dependent variable: {self.dependent_variable}")
            if self.connection_filter_percentage is not None:
                print(f"Connection filtering: Top {self.connection_filter_percentage}% strongest connections")
            else:
                print(f"Connection filtering: None (using all connections)")
            print(f"Total network pairs processed: {len(summary_df)}")
            print(f"Significant correlations (p < 0.05): {summary_df['Significant'].sum()}")
            print(f"Highly significant (p < 0.01): {summary_df['Highly_Significant'].sum()}")
            
            if len(summary_df) > 0:
                print(f"\nTop 5 strongest correlations:")
                for _, row in summary_df.head().iterrows():
                    sig_marker = "***" if row['P_Value'] < 0.001 else "**" if row['P_Value'] < 0.01 else "*" if row['P_Value'] < 0.05 else ""
                    edges_info = f"({row['N_Edges_Used']}/{row['N_Edges_Original']} edges)" if self.connection_filter_percentage else f"({row['N_Edges_Used']} edges)"
                    print(f"  {row['Network_Pair']} {edges_info}: r = {row['Partial_Correlation']:.3f}, p = {row['P_Value']:.3f}{sig_marker}")
            
            return summary_df
        
        else:
            print("No successful analyses completed")
            return None


def compare_filtering_strategies(csv_file_path, percentages=[10, 20, 30]):
    """
    Compare how different filtering percentages affect connection selection for a single network pair.
    
    Parameters:
    -----------
    csv_file_path : str or Path
        Path to a network pair CSV file
    percentages : list
        List of top percentages to compare (e.g., [10, 20, 30])
        
    Returns:
    --------
    pandas.DataFrame
        Summary comparison of filtering strategies
    """
    print(f"\nComparing filtering strategies for: {Path(csv_file_path).name}")
    print("=" * 60)
    
    # Load the network pair data
    network_df = pd.read_csv(csv_file_path)
    total_connections = len(network_df)
    
    if 'weight' not in network_df.columns:
        print("No 'weight' column found. Cannot perform filtering comparison.")
        return None
    
    print(f"Total connections in network: {total_connections}")
    print(f"Weight range: {network_df['weight'].min():.6f} to {network_df['weight'].max():.6f}")
    print(f"Weight mean ± std: {network_df['weight'].mean():.6f} ± {network_df['weight'].std():.6f}")
    print()
    
    results = []
    
    for pct in percentages:
        filtered_df, threshold = select_strongest_connections(network_df, pct)
        
        results.append({
            'Top_Percentage': pct,
            'Threshold_Weight': threshold,
            'N_Connections': len(filtered_df),
            'Actual_Percentage': len(filtered_df) / total_connections * 100,
            'Mean_Weight': filtered_df['weight'].mean(),
            'Min_Weight': filtered_df['weight'].min(),
            'Max_Weight': filtered_df['weight'].max()
        })
        print()
    
    # Create summary table
    summary_df = pd.DataFrame(results)
    print("\nSummary Comparison:")
    print(summary_df.round(4))
    
    return summary_df


def main():
    """Main function to run the analysis with easy configuration options."""
    
    # =================== EASY CONFIGURATION ===================
    
    # 1. Choose the behavioral variable to analyze
    DEPENDENT_VARIABLE = 'F3'  
    
    # 2. Choose connection filtering (set to None to use all connections)
    CONNECTION_FILTER_PERCENTAGE = 10 # Top 10% strongest connections
    # CONNECTION_FILTER_PERCENTAGE = None  # Use all connections (uncomment this line instead)
    
    # ===========================================================
    
    print(f"Configuration:")
    print(f"  Dependent variable: {DEPENDENT_VARIABLE}")
    if CONNECTION_FILTER_PERCENTAGE is not None:
        print(f"  Connection filtering: Top {CONNECTION_FILTER_PERCENTAGE}% strongest connections")
    else:
        print(f"  Connection filtering: None (using all connections)")
    print()
    
    # Initialize and run analyzer
    analyzer = NetworkBehaviorCorrelations(
        dependent_variable=DEPENDENT_VARIABLE,
        connection_filter_percentage=CONNECTION_FILTER_PERCENTAGE
    )
    
    results = analyzer.run_analysis()
    
    if results is not None:
        print(f"\n{'='*80}")
        print("ANALYSIS COMPLETE!")
        print(f"Results saved in: {analyzer.output_dir}")
        if CONNECTION_FILTER_PERCENTAGE is not None:
            print(f"Filtered connections saved in: {analyzer.filtered_connections_dir}")
        print(f"{'='*80}")
    else:
        print("\nAnalysis failed!")
    
    return results


if __name__ == "__main__":
    results = main()