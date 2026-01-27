import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import scipy.io
import pandas as pd
from scipy.stats import pearsonr
from scipy import sparse
import glob
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import matplotlib.patches as patches
from collections import defaultdict

class BrainNetworkAnalyzer:
    """
    Brain Network Analyzer for connectivity analysis with network-level statistics.
    
    Addresses critical selection bias bug by including all edges (including zeros)
    in network analysis to ensure consistent edge counts across observed and permuted data.
    
    Key design principles:
    - Connectivity matrices are 148x148 or 164x164
    - Matrix remains intact during analysis (no node removal)
    - Nodes specified in removal lists are SKIPPED during network analysis
    - Network assignment files contain all nodes (1-148 or 1-164)
    - For 148x148 matrices: skips nodes in nodes_to_remove_148
    - For 164x164 matrices: skips nodes in nodes_to_remove_164
    - ALL EDGES (including zeros) are included in statistical analysis
    """
    def __init__(self):
        # Define nodes to remove for different matrix sizes (1-based indexing)
        # These lists specify which nodes to remove from the original matrices
        # 164x164 â†’ 124x124 after removing 40 nodes
        self.nodes_to_remove_164 = [
            1, 8, 14, 30, 34, 36, 37, 39, 40, 47, 53, 54, 55, 59, 64, 66, 67, 68,
            70, 72, 90, 97, 103, 119, 123, 125, 126, 128, 129, 136, 142, 143,
            144, 148, 153, 155, 156, 157, 159, 161
        ]
        
        # 148x148 â†’ 108x108 after removing 40 nodes
        self.nodes_to_remove_148 = [
            1, 8, 14, 30, 34, 36, 37, 39, 40, 47, 53, 54, 55, 59, 64, 66, 67, 68, 
            70, 72, 75, 82, 88, 104, 108, 110, 111, 113, 114, 121, 127, 128, 129, 
            133, 138, 140, 141, 142, 144, 146
        ]
        
        self.nodes_to_remove = None
        self.nodes_to_remove_0based = None
        self.matrix_size = None
        self.behavioral_data = None
        self.network_assignment = None
        self.network_index_base = 1  # Default to 1-based indexing
        self.wAdjMat = None  # Store the weighted adjacency matrix
        self.valid_indices = None  # Store valid indices after filtering
        
    def load_behavioral_data(self, filepath='data/behaviour/behavioural_covariates.SC_225.csv'):
        """Load behavioral data and extract Musical Training Index (F3)."""
        try:
            self.behavioral_data = pd.read_csv(filepath)
            print(f"Loaded behavioral data: {self.behavioral_data.shape}")
            
            if 'F3' in self.behavioral_data.columns:
                valid_entries = self.behavioral_data['F3'].notna().sum()
                print(f"Musical Training Index (F3) found with {valid_entries} valid entries")
                print(f"F3 statistics:\n{self.behavioral_data['F3'].describe()}")
            else:
                print("Warning: F3 column not found in behavioral data")
                print(f"Available columns: {list(self.behavioral_data.columns)}")
                
        except FileNotFoundError:
            print(f"Error: File {filepath} not found")
        except Exception as e:
            print(f"Error loading behavioral data: {e}")

    def load_network_assignment(self, filepath='data/network_assignment/mapping_destrieux_yeo_C.csv', index_base=1):
        """Load network assignment data and specify index base."""
        try:
            self.network_assignment = pd.read_csv(filepath)
            self.network_index_base = index_base
            print(f"Loaded network assignment: {self.network_assignment.shape}")
            print(f"Networks found: {list(self.network_assignment.columns)}")
            print(f"Assuming {index_base}-based indexing")
            
            # Count total nodes in assignment
            total_nodes = 0
            for network in self.network_assignment.columns:
                nodes = self.network_assignment[network].dropna()
                total_nodes += len(nodes)
            print(f"Total nodes in assignment: {total_nodes}")
            print("This should match your filtered matrix size (123x123 or 107x107)")
            
        except FileNotFoundError:
            print(f"Error: File {filepath} not found")
        except Exception as e:
            print(f"Error loading network assignment: {e}")

    def plot_musical_behavior_correlations(self, save_path='results/musical_behavior_correlations.pdf'):
        """
        Create scatterplots showing partial correlations between F3, RhythmScore, MelodyScore, and TotalMETScore,
        controlling for Age and Gender.
        
        Parameters:
        -----------
        save_path : str
            Path to save the correlation plot
        """
        if self.behavioral_data is None:
            print("Error: Behavioral data not loaded. Call load_behavioral_data() first.")
            return
        
        # Check if required columns exist
        required_columns = ['F3', 'RhythmScore', 'MelodyScore', 'TotalMETScore', 'Age', 'Gender']
        missing_columns = [col for col in required_columns if col not in self.behavioral_data.columns]
        
        if missing_columns:
            print(f"Error: Missing columns in behavioral data: {missing_columns}")
            print(f"Available columns: {list(self.behavioral_data.columns)}")
            return
        
        # Extract the six measures
        data_subset = self.behavioral_data[required_columns].copy()
        
        # Remove rows with any missing values
        data_clean = data_subset.dropna()
        
        if len(data_clean) == 0:
            print("Error: No complete data available for all six measures")
            return
        
        print(f"Analyzing partial correlations for {len(data_clean)} participants with complete data")
        print("Controlling for Age and Gender")
        
        # Function to calculate partial correlation
        def partial_correlation(x, y, covariates):
            """Calculate partial correlation between x and y, controlling for covariates."""
            
            # Add constant to covariates for regression
            covariates_with_const = sm.add_constant(covariates)
            
            # Regress x on covariates and get residuals
            model_x = sm.OLS(x, covariates_with_const).fit()
            residuals_x = model_x.resid
            
            # Regress y on covariates and get residuals
            model_y = sm.OLS(y, covariates_with_const).fit()
            residuals_y = model_y.resid
            
            # Calculate correlation between residuals
            from scipy.stats import pearsonr
            r, p = pearsonr(residuals_x, residuals_y)
            
            return r, p, residuals_x, residuals_y
        
        # Prepare covariates (Age and Gender)
        # Convert Gender from 1,2 coding to 0,1 coding
        gender_numeric = data_clean['Gender'].copy()
        if gender_numeric.dtype == 'object' or gender_numeric.dtype.name == 'category':
            # Handle categorical gender
            unique_values = gender_numeric.unique()
            print(f"Gender values found: {unique_values}")
            gender_numeric = pd.Categorical(gender_numeric).codes
        else:
            # Handle numeric gender (1,2 Ã¢â€ â€™ 0,1)
            unique_values = gender_numeric.unique()
            print(f"Gender values found: {unique_values}")
            if set(unique_values).issubset({1, 2}):
                # Convert 1,2 to 0,1
                gender_numeric = gender_numeric - 1
                print("Converted Gender coding from (1,2) to (0,1)")
            elif not set(unique_values).issubset({0, 1}):
                print("Warning: Unexpected Gender values. Using as-is.")
        
        covariates = np.column_stack([data_clean['Age'], gender_numeric])
        
        # Create figure with subplots (2x2 grid for four correlations)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Musical Behavior Partial Correlations\n(Controlling for Age and Gender)', 
                    fontsize=16, fontweight='bold')
        
        # Calculate partial correlations and plot residuals
        
        # F3 vs RhythmScore (partial)
        r_f3_rhythm, p_f3_rhythm, resid_f3, resid_rhythm = partial_correlation(
            data_clean['F3'], data_clean['RhythmScore'], covariates)
        
        axes[0, 0].scatter(resid_f3, resid_rhythm, alpha=0.6, color='skyblue', s=50)
        axes[0, 0].set_xlabel('F3 Residuals (after controlling for Age & Gender)')
        axes[0, 0].set_ylabel('Rhythm Score Residuals')
        axes[0, 0].set_title(f'F3 vs Rhythm Score (Partial)\nr = {r_f3_rhythm:.3f}, p = {p_f3_rhythm:.3f}')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(resid_f3, resid_rhythm, 1)
        p_line = np.poly1d(z)
        axes[0, 0].plot(resid_f3, p_line(resid_f3), "r--", alpha=0.8)
        
        # F3 vs MelodyScore (partial)
        r_f3_melody, p_f3_melody, _, resid_melody = partial_correlation(
            data_clean['F3'], data_clean['MelodyScore'], covariates)
        
        axes[0, 1].scatter(resid_f3, resid_melody, alpha=0.6, color='lightcoral', s=50)
        axes[0, 1].set_xlabel('F3 Residuals (after controlling for Age & Gender)')
        axes[0, 1].set_ylabel('Melody Score Residuals')
        axes[0, 1].set_title(f'F3 vs Melody Score (Partial)\nr = {r_f3_melody:.3f}, p = {p_f3_melody:.3f}')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(resid_f3, resid_melody, 1)
        p_line = np.poly1d(z)
        axes[0, 1].plot(resid_f3, p_line(resid_f3), "r--", alpha=0.8)
        
        # F3 vs TotalMETScore (partial) - NEW
        r_f3_total, p_f3_total, _, resid_total = partial_correlation(
            data_clean['F3'], data_clean['TotalMETScore'], covariates)
        
        axes[1, 0].scatter(resid_f3, resid_total, alpha=0.6, color='lightgreen', s=50)
        axes[1, 0].set_xlabel('F3 Residuals (after controlling for Age & Gender)')
        axes[1, 0].set_ylabel('Total MET Score Residuals')
        axes[1, 0].set_title(f'F3 vs Total MET Score (Partial)\nr = {r_f3_total:.3f}, p = {p_f3_total:.3f}')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(resid_f3, resid_total, 1)
        p_line = np.poly1d(z)
        axes[1, 0].plot(resid_f3, p_line(resid_f3), "r--", alpha=0.8)
        
        # Summary statistics table (moved to bottom right)
        axes[1, 1].axis('off')
        
        # Also calculate zero-order (simple) correlations for comparison
        from scipy.stats import pearsonr
        r_simple_f3_rhythm, p_simple_f3_rhythm = pearsonr(data_clean['F3'], data_clean['RhythmScore'])
        r_simple_f3_melody, p_simple_f3_melody = pearsonr(data_clean['F3'], data_clean['MelodyScore'])
        r_simple_f3_total, p_simple_f3_total = pearsonr(data_clean['F3'], data_clean['TotalMETScore'])
        
        # Display comparison table
        table_text = "Partial Correlations (controlling for Age & Gender):\n\n"
        table_text += f"{'Relationship':>20} {'Partial r':>10} {'Simple r':>10} {'Difference':>10}\n"
        table_text += f"{'-'*50}\n"
        table_text += f"{'F3 vs Rhythm':>20} {r_f3_rhythm:>10.3f} {r_simple_f3_rhythm:>10.3f} {abs(r_f3_rhythm - r_simple_f3_rhythm):>10.3f}\n"
        table_text += f"{'F3 vs Melody':>20} {r_f3_melody:>10.3f} {r_simple_f3_melody:>10.3f} {abs(r_f3_melody - r_simple_f3_melody):>10.3f}\n"
        table_text += f"{'F3 vs Total MET':>20} {r_f3_total:>10.3f} {r_simple_f3_total:>10.3f} {abs(r_f3_total - r_simple_f3_total):>10.3f}\n\n"
        
        # Add covariate effects
        table_text += "Covariate Information:\n"
        table_text += f"Age: M = {data_clean['Age'].mean():.1f}, SD = {data_clean['Age'].std():.1f}\n"
        if data_clean['Gender'].dtype == 'object':
            gender_counts = data_clean['Gender'].value_counts()
            table_text += f"Gender: {dict(gender_counts)}\n"
        else:
            original_values = sorted(data_clean['Gender'].unique())
            table_text += f"Gender: {original_values} Ã¢â€ â€™ coded as (0,1)\n"
        
        table_text += f"\nN = {len(data_clean)} participants"
        
        axes[1, 1].text(0.05, 0.95, table_text, transform=axes[1, 1].transAxes, 
                    fontsize=9, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        
        # Save figure
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        plt.close(fig)
        
        # Print detailed correlation results
        print("\n" + "="*70)
        print("MUSICAL BEHAVIOR PARTIAL CORRELATIONS")
        print("(Controlling for Age and Gender)")
        print("="*70)
        print(f"Sample size: {len(data_clean)} participants")
        print(f"Gender coding: {sorted(data_clean['Gender'].unique())} Ã¢â€ â€™ (0,1)")
        
        print(f"\nPartial Correlation Results:")
        print(f"F3 vs Rhythm Score: r = {r_f3_rhythm:.3f}, p = {p_f3_rhythm:.3f}")
        print(f"F3 vs Melody Score: r = {r_f3_melody:.3f}, p = {p_f3_melody:.3f}")
        print(f"F3 vs Total MET Score: r = {r_f3_total:.3f}, p = {p_f3_total:.3f}")
        
        print(f"\nComparison with Simple Correlations:")
        print(f"F3 vs Rhythm: Partial r = {r_f3_rhythm:.3f}, Simple r = {r_simple_f3_rhythm:.3f} (ÃŽâ€ = {abs(r_f3_rhythm - r_simple_f3_rhythm):.3f})")
        print(f"F3 vs Melody: Partial r = {r_f3_melody:.3f}, Simple r = {r_simple_f3_melody:.3f} (ÃŽâ€ = {abs(r_f3_melody - r_simple_f3_melody):.3f})")
        print(f"F3 vs Total MET: Partial r = {r_f3_total:.3f}, Simple r = {r_simple_f3_total:.3f} (ÃŽâ€ = {abs(r_f3_total - r_simple_f3_total):.3f})")
        
        return {
            'partial_correlations': {
                'F3_vs_Rhythm': {'r': r_f3_rhythm, 'p': p_f3_rhythm},
                'F3_vs_Melody': {'r': r_f3_melody, 'p': p_f3_melody},
                'F3_vs_TotalMET': {'r': r_f3_total, 'p': p_f3_total}
            },
            'simple_correlations': {
                'F3_vs_Rhythm': {'r': r_simple_f3_rhythm, 'p': p_simple_f3_rhythm},
                'F3_vs_Melody': {'r': r_simple_f3_melody, 'p': p_simple_f3_melody},
                'F3_vs_TotalMET': {'r': r_simple_f3_total, 'p': p_simple_f3_total}
            },
            'descriptive_stats': data_clean.describe(),
            'sample_size': len(data_clean),
            'covariates': ['Age', 'Gender'],
            'gender_coding': 'Converted from (1,2) to (0,1)'
        }       

    def load_results_matrix(self, filepath, matrix_path=None):
        """
        Load weighted matrix from .mat file with support for nested structures.
        
        Parameters:
        -----------
        filepath : str
            Path to the .mat file
        matrix_path : str or None
            Dot-separated path to the matrix within the .mat file
            Example: 'NBSPredict.results.svmR.wAdjMat'
            If None, attempts to auto-detect the matrix
            
        Returns:
        --------
        tuple
            (matrix, available_keys) where matrix is the loaded data or None if failed
        """
        try:
            mat_data = scipy.io.loadmat(filepath)
            
            # If a specific path is provided, navigate to it
            if matrix_path:
                matrix, _ = self._navigate_mat_structure(mat_data, matrix_path)
                if matrix is not None:
                    # Convert sparse to dense if needed
                    if sparse.issparse(matrix):
                        matrix = matrix.toarray()
                    self.wAdjMat = matrix
                return matrix, None
            
            # Otherwise, try to auto-detect
            # First, check for NBSPredict structure (most common case)
            if 'NBSPredict' in mat_data:
                nbspredict = mat_data['NBSPredict']
                
                # Try to navigate common NBSPredict paths
                common_paths = [
                    'NBSPredict.results.svmR.wAdjMat',
                    'NBSPredict.results.wAdjMat',
                    'NBSPredict.wAdjMat'
                ]
                
                for path in common_paths:
                    matrix, _ = self._navigate_mat_structure(mat_data, path)
                    if matrix is not None:
                        print(f"Auto-detected matrix at: {path}")
                        # Convert sparse to dense if needed
                        if sparse.issparse(matrix):
                            matrix = matrix.toarray()
                        self.wAdjMat = matrix
                        return matrix, None
                
                # If not found, show structure
                print("NBSPredict structure found but couldn't auto-detect matrix.")
                self._print_mat_structure(mat_data, 'NBSPredict')
                return None, ['See structure above']
            
            # Fallback to simple key detection
            possible_keys = [k for k in mat_data.keys() if not k.startswith('__')]
            
            if not possible_keys:
                print(f"Error: No valid data keys found in {filepath}")
                return None, None
                
            # Auto-detect common matrix keys
            common_keys = ['connectivity', 'matrix', 'adjacency', 'corrmat', 'weights', 'wAdjMat']
            for key in common_keys:
                if key in mat_data:
                    matrix = mat_data[key]
                    print(f"Loaded matrix using detected key '{key}': {matrix.shape}")
                    if sparse.issparse(matrix):
                        matrix = matrix.toarray()
                    self.wAdjMat = matrix
                    return matrix, None
            
            # If no common keys, use first key
            matrix = mat_data[possible_keys[0]]
            print(f"Loaded matrix using first available key '{possible_keys[0]}': {matrix.shape}")
            if sparse.issparse(matrix):
                matrix = matrix.toarray()
            self.wAdjMat = matrix
            return matrix, possible_keys
            
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None, None
        
    def save_matrix_to_mat(self, output_path='results/extracted_matrix.mat', 
                       matrix=None, variable_name='wAdjMat'):
        """
        Save the weighted adjacency matrix to a .mat file.
        
        Parameters:
        -----------
        output_path : str
            Path where to save the .mat file
        matrix : numpy.ndarray or None
            Matrix to save. If None, uses self.wAdjMat
        variable_name : str
            Name of the variable in the .mat file (default: 'wAdjMat')
        
        Returns:
        --------
        bool
            True if successful, False otherwise
        """
        import scipy.io
        from pathlib import Path
        
        # Use provided matrix or default to stored wAdjMat
        if matrix is None:
            matrix = self.wAdjMat
        
        if matrix is None:
            print("Error: No matrix to save. Load a matrix first.")
            return False
        
        try:
            # Ensure output directory exists
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Create dictionary with the matrix
            mat_dict = {variable_name: matrix}
            
            # Save to .mat file
            scipy.io.savemat(output_path, mat_dict)
            
            print(f"Successfully saved matrix to: {output_path}")
            print(f"Matrix shape: {matrix.shape}")
            print(f"Variable name in .mat file: '{variable_name}'")
            
            # Verify the file was saved correctly by loading it back
            verification = scipy.io.loadmat(output_path)
            if variable_name in verification:
                loaded_matrix = verification[variable_name]
                if loaded_matrix.shape == matrix.shape:
                    print("✓ Verification successful: Matrix saved and loaded correctly")
                else:
                    print("⚠ Warning: Loaded matrix shape differs from saved matrix")
            
            return True
            
        except Exception as e:
            print(f"Error saving matrix to .mat file: {e}")
            return False

    def _navigate_mat_structure(self, mat_data, path):
        """
        Navigate through nested MATLAB structure using dot notation path.
        
        Parameters:
        -----------
        mat_data : dict
            Loaded .mat file data
        path : str
            Dot-separated path (e.g., 'NBSPredict.results.svmR.wAdjMat')
            
        Returns:
        --------
        tuple
            (data, None) if successful, (None, error_msg) if failed
        """
        try:
            path_parts = path.split('.')
            current = mat_data
            
            for i, part in enumerate(path_parts):
                if isinstance(current, dict) and part in current:
                    current = current[part]
                elif hasattr(current, 'dtype') and hasattr(current, 'item'):
                    # Handle MATLAB structures loaded as numpy arrays
                    if current.dtype.names and part in current.dtype.names:
                        current = current[part].item()
                    else:
                        available = list(current.dtype.names) if current.dtype.names else []
                        print(f"Error: '{part}' not found at level {i+1}")
                        print(f"Available fields: {available}")
                        return None, f"Path not found: {'.'.join(path_parts[:i+1])}"
                else:
                    print(f"Error navigating path at '{part}'")
                    return None, f"Invalid path at: {'.'.join(path_parts[:i+1])}"
            
            # Final validation
            if isinstance(current, np.ndarray) or sparse.issparse(current):
                print(f"Successfully loaded matrix from path '{path}': shape {current.shape}")
                return current, None
            else:
                print(f"Warning: Path '{path}' found but data is not a numpy array")
                return current, None
                
        except Exception as e:
            print(f"Error navigating structure: {e}")
            return None, str(e)

    def _print_mat_structure(self, mat_data, key, level=0, max_level=3):
        """Print the structure of a MATLAB file for debugging."""
        indent = "  " * level
        
        if level > max_level:
            return
            
        if key in mat_data:
            data = mat_data[key]
            print(f"{indent}{key}: {type(data)}")
            
            if hasattr(data, 'dtype') and data.dtype.names:
                print(f"{indent}  Fields: {list(data.dtype.names)}")
                if level < max_level:
                    for field in data.dtype.names:
                        try:
                            field_data = data[field].item()
                            print(f"{indent}  {field}: {type(field_data)}")
                            if hasattr(field_data, 'dtype') and field_data.dtype.names:
                                print(f"{indent}    Sub-fields: {list(field_data.dtype.names)}")
                        except:
                            pass

    def _set_nodes_to_remove(self, matrix_size):
        """Set nodes to remove based on matrix size."""
        if matrix_size == 164:
            current_remove = self.nodes_to_remove_164
            print(f"Using nodes_to_remove_164 for {matrix_size}x{matrix_size} matrix")
        elif matrix_size == 148:
            current_remove = self.nodes_to_remove_148
            print(f"Using nodes_to_remove_148 for {matrix_size}x{matrix_size} matrix")
        else:
            raise ValueError(f"Unsupported matrix size: {matrix_size}. Supported sizes: 164, 148")
        
        # Only update if size changes
        if self.matrix_size != matrix_size or self.nodes_to_remove != current_remove:
            self.matrix_size = matrix_size
            self.nodes_to_remove = current_remove.copy()
            self.nodes_to_remove_0based = [node - 1 for node in self.nodes_to_remove]
            print(f"Nodes to remove (1-based): {len(self.nodes_to_remove)} nodes")

    def remove_nodes_from_matrix(self, connectivity_matrix):
        """Remove specified nodes from connectivity matrix."""
        if not isinstance(connectivity_matrix, np.ndarray):
            connectivity_matrix = np.array(connectivity_matrix)
        
        if connectivity_matrix.shape[0] != connectivity_matrix.shape[1]:
            raise ValueError("Connectivity matrix must be square")
        
        matrix_size = connectivity_matrix.shape[0]
        self._set_nodes_to_remove(matrix_size)
        
        # Validate we're using the correct removal list
        if matrix_size == 148 and len(self.nodes_to_remove) != len(self.nodes_to_remove_148):
            print("Warning: Using wrong node removal list for 148x148 matrix")
        elif matrix_size == 164 and len(self.nodes_to_remove) != len(self.nodes_to_remove_164):
            print("Warning: Using wrong node removal list for 164x164 matrix")
        
        all_indices = np.arange(matrix_size)
        valid_indices = np.setdiff1d(all_indices, self.nodes_to_remove_0based)
        filtered_matrix = connectivity_matrix[np.ix_(valid_indices, valid_indices)]
        
        print(f"Matrix reduced from {connectivity_matrix.shape} to {filtered_matrix.shape}")
        print(f"Removed {len(self.nodes_to_remove_0based)} nodes using nodes_to_remove_{matrix_size}")
        
        # Validate final size
        expected_size = matrix_size - len(self.nodes_to_remove)
        if filtered_matrix.shape[0] != expected_size:
            print(f"Warning: Expected {expected_size}x{expected_size} but got {filtered_matrix.shape}")
        
        # Store for later use
        self.valid_indices = valid_indices
        
        return filtered_matrix, valid_indices

    def get_filtered_network_assignment(self, valid_indices=None):
        """Get network assignments - no filtering needed as nodes are already removed."""
        if self.network_assignment is None:
            print("Network assignment not loaded")
            return None
        
        # Network assignment already has the correct nodes (post-removal)
        # Just return a copy
        return self.network_assignment.copy()

    def create_node_to_network_mapping(self, filtered_network_assignment=None):
        """Create a mapping of node index to network name."""
        if filtered_network_assignment is None:
            filtered_network_assignment = self.get_filtered_network_assignment()
        
        if filtered_network_assignment is None:
            return None
        
        node_to_network = {}
        # First, populate the entire dictionary
        for network in filtered_network_assignment.columns:
            nodes = filtered_network_assignment[network].dropna().astype(int).tolist()
            for node in nodes:
                # Nodes in network assignment correspond to matrix indices
                node_to_network[node] = network

        if not node_to_network:
            print("No node-to-network mappings were created.")
            return None

        # --- Moved DataFrame creation and sorting outside the loop ---

        # 1. Convert the completed dictionary to a DataFrame
        df = pd.DataFrame(list(node_to_network.items()), columns=['Node', 'Network'])
        
        # 2. Sort the DataFrame by the 'Node' column
        df.sort_values(by='Node', inplace=True)
        
        # 3. Save the sorted DataFrame
        df.to_csv(Path('data/network_assignment') / 'node_to_network_mapping.csv', index=False)
        
        print(f"Created node-to-network mapping with {len(node_to_network)} nodes")
        
        # Returning the dictionary as before, but you could also return the DataFrame `df`
        return node_to_network

    def analyze_network_predictive_patterns(self, wAdjMat, node_to_network=None, skip_nodes=None):
        """
        Analyze predictive contribution and integration/segregation patterns.
        
        Includes ALL edges (including zeros) to prevent selection bias.
        This ensures consistent edge counts across observed and permuted data.
        """
        if node_to_network is None:
            node_to_network = self.create_node_to_network_mapping()
        
        if node_to_network is None:
            print("Error: Could not create node to network mapping")
            return None
        
        # Get nodes to skip
        if skip_nodes is None:
            skip_nodes = self.nodes_to_remove if self.nodes_to_remove else []
        
        unique_networks = list(set(node_to_network.values()))
        results = {}
        
        for i, net1 in enumerate(unique_networks):
            for j, net2 in enumerate(unique_networks[i:], i):  # Start from i to avoid duplicates
                # Get nodes for each network, excluding nodes to skip
                nodes1 = [n-1 for n, net in node_to_network.items() 
                         if net == net1 and n not in skip_nodes]
                nodes2 = [n-1 for n, net in node_to_network.items() 
                         if net == net2 and n not in skip_nodes]
                
                # Extract weights between these networks
                weights = []
                if net1 == net2:  # Within-network
                    for idx1, n1 in enumerate(nodes1):
                        for n2 in nodes1[idx1+1:]:  # Upper triangle only
                            w = wAdjMat[n1, n2]
                            # Include ALL edges, including zeros
                            weights.append(w)
                else:  # Between-network
                    for n1 in nodes1:
                        for n2 in nodes2:
                            w = wAdjMat[n1, n2]
                            # Include ALL edges, including zeros
                            weights.append(w)
                
                # Always compute stats even if all weights are zero
                weights = np.array(weights)
                results[f"{net1}-{net2}"] = {
                    'total_predictive_strength': np.sum(np.abs(weights)),
                    'mean_weight': np.mean(weights),
                    'mean_abs_weight': np.mean(np.abs(weights)),
                    'positive_sum': np.sum(weights[weights > 0]) if np.any(weights > 0) else 0,
                    'negative_sum': np.sum(weights[weights < 0]) if np.any(weights < 0) else 0,
                    'integration_score': np.sum(weights),  # Net effect
                    'n_positive': int(np.sum(weights > 0)),
                    'n_negative': int(np.sum(weights < 0)),
                    'n_total': len(weights),  # Now fixed across permutations
                    'segregation_index': np.sum(weights < 0) / len(weights) if len(weights) > 0 else 0,
                    'weights': weights  # Store for permutation testing
                }
        
        return results

    def save_edge_level_data(self, wAdjMat, node_to_network=None, skip_nodes=None, 
                        output_path='results/edge_level_data.csv'):
        """
        Save individual edge data with network assignments.
        
        Includes ALL edges (including zeros) for consistency.
        """
        if node_to_network is None:
            node_to_network = self.create_node_to_network_mapping()
        
        if node_to_network is None:
            print("Error: Could not create node to network mapping")
            return None
        
        # Get nodes to skip (exact same logic)
        if skip_nodes is None:
            skip_nodes = self.nodes_to_remove if self.nodes_to_remove else []
        
        unique_networks = list(set(node_to_network.values()))
        edge_data = []  # Instead of results = {}
        
        # Exact same network pair iteration
        for i, net1 in enumerate(unique_networks):
            for j, net2 in enumerate(unique_networks[i:], i):
                # Exact same node filtering
                nodes1 = [n-1 for n, net in node_to_network.items() 
                        if net == net1 and n not in skip_nodes]
                nodes2 = [n-1 for n, net in node_to_network.items() 
                        if net == net2 and n not in skip_nodes]
                
                # Exact same within-network vs between-network logic
                if net1 == net2:  # Within-network
                    connection_type = "within"
                    for idx1, n1 in enumerate(nodes1):
                        for n2 in nodes1[idx1+1:]:  # Same upper triangle logic
                            w = wAdjMat[n1, n2]
                            # Include ALL edges, including zeros
                            edge_data.append({
                                'idx_1': n1 + 1,  # Convert back to 1-based
                                'idx_2': n2 + 1,
                                'weight': w,
                                'network_1': net1,
                                'network_2': net2,
                                'network_connection_type': connection_type
                            })
                else:  # Between-network
                    connection_type = "between"
                    for n1 in nodes1:
                        for n2 in nodes2:  # Same logic
                            w = wAdjMat[n1, n2]
                            # Include ALL edges, including zeros
                            edge_data.append({
                                'idx_1': n1 + 1,  # Convert back to 1-based
                                'idx_2': n2 + 1,
                                'weight': w,
                                'network_1': net1,
                                'network_2': net2,
                                'network_connection_type': connection_type
                            })
        
        # Save to CSV
        df = pd.DataFrame(edge_data)
        df.to_csv(output_path, index=False)
        print(f"Saved {len(edge_data)} edges (including zeros) to {output_path}")
        
        # Print breakdown of zero vs non-zero edges
        non_zero_edges = len(df[df['weight'] != 0])
        zero_edges = len(df[df['weight'] == 0])
        print(f"  - Non-zero edges: {non_zero_edges}")
        print(f"  - Zero edges: {zero_edges}")
        print(f"  - Total edges: {len(df)}")
        
        return df
    
    def split_edge_data_by_network_pairs(self, edge_data_path=None, output_dir=None):
        """
        Split edge-level data CSV into separate files for each unique network pair.
        
        This function reads the edge_level_data.csv file and creates separate CSV files
        for each unique (network_1, network_2) combination. It treats (A, B) and (B, A)
        as distinct pairs.
        
        Parameters:
        -----------
        edge_data_path : str or Path, optional
            Path to edge_level_data.csv. If None, searches in default locations based
            on the folder tree structure.
        output_dir : str or Path, optional
            Directory to save split files. If None, creates 'network_pairs' subdirectory
            in the same directory as the input file.
            
        Returns:
        --------
        dict
            Dictionary mapping network pair tuples to their output file paths
            Example: {('Visual', 'Somatomotor'): Path('output/Visual-Somatomotor.csv'), ...}
        """
        import re
        from collections import defaultdict
        
        # Step 1: Locate the edge data file
        if edge_data_path is None:
            # Search in default locations based on tree structure
            possible_paths = [
                Path('results/network_statistics/edge_level_data.csv'),
                Path('results/edge_level_data.csv'),
                Path('edge_level_data.csv')
            ]
            
            for path in possible_paths:
                if path.exists():
                    edge_data_path = path
                    print(f"Found edge data at: {edge_data_path}")
                    break
            else:
                print("Error: Could not find edge_level_data.csv in expected locations:")
                for path in possible_paths:
                    print(f"  - {path}")
                return None
        else:
            edge_data_path = Path(edge_data_path)
            if not edge_data_path.exists():
                print(f"Error: Edge data file not found at: {edge_data_path}")
                return None
        
        # Step 2: Set up output directory
        if output_dir is None:
            # Create network_pairs subdirectory in the same location as input file
            output_dir = edge_data_path.parent / 'network_pairs'
        else:
            output_dir = Path(output_dir)
        
        # Create output directory if it doesn't exist
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_dir}")
        
        # Step 3: Read the CSV file
        try:
            df = pd.read_csv(edge_data_path)
            print(f"Loaded edge data: {len(df)} edges")
            
            # Check for required columns
            required_columns = ['idx_1', 'idx_2', 'weight', 'network_1', 'network_2', 'network_connection_type']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                print(f"Error: Missing required columns: {missing_columns}")
                print(f"Available columns: {list(df.columns)}")
                return None
            
            # Check for extra columns and warn
            extra_columns = [col for col in df.columns if col not in required_columns]
            if extra_columns:
                print(f"Warning: Found additional columns that will be preserved: {extra_columns}")
            
        except Exception as e:
            print(f"Error reading edge data file: {e}")
            return None
        
        # Step 4: Identify unique network pairs
        # Create a list of all unique (network_1, network_2) combinations
        network_pairs = df[['network_1', 'network_2']].drop_duplicates()
        unique_pairs = [(row['network_1'], row['network_2']) for _, row in network_pairs.iterrows()]
        
        print(f"\nFound {len(unique_pairs)} unique network pairs:")
        for net1, net2 in sorted(unique_pairs):
            count = len(df[(df['network_1'] == net1) & (df['network_2'] == net2)])
            print(f"  {net1} â†’ {net2}: {count} edges")
        
        # Step 5: Function to sanitize network names for filenames
        def sanitize_filename(name):
            """Replace characters that might be invalid in filenames."""
            # Replace common problematic characters with underscores
            sanitized = re.sub(r'[<>:"/\\|?*\s]', '_', str(name))
            # Remove any remaining non-alphanumeric characters except underscore and hyphen
            sanitized = re.sub(r'[^a-zA-Z0-9_-]', '', sanitized)
            return sanitized
        
        # Step 6: Split data and save to separate files
        output_files = {}
        successful_splits = 0
        failed_splits = 0
        
        for net1, net2 in unique_pairs:
            # Filter data for this network pair
            pair_data = df[(df['network_1'] == net1) & (df['network_2'] == net2)]
            
            if len(pair_data) == 0:
                print(f"Warning: No edges found for {net1} â†’ {net2}, skipping")
                failed_splits += 1
                continue
            
            # Create filename
            safe_net1 = sanitize_filename(net1)
            safe_net2 = sanitize_filename(net2)
            filename = f"{safe_net1}-{safe_net2}.csv"
            filepath = output_dir / filename
            
            try:
                # Save to CSV
                pair_data.to_csv(filepath, index=False)
                output_files[(net1, net2)] = filepath
                successful_splits += 1
                
                # Log success with edge count
                if len(pair_data) < 10:  # Warn if very few edges
                    print(f"  âš  Saved {net1} â†’ {net2}: {len(pair_data)} edges (low count) â†’ {filename}")
                else:
                    print(f"  âœ“ Saved {net1} â†’ {net2}: {len(pair_data)} edges â†’ {filename}")
                    
            except Exception as e:
                print(f"  âœ— Error saving {net1} â†’ {net2}: {e}")
                failed_splits += 1
        
        # Step 7: Summary statistics
        print(f"\n{'='*60}")
        print(f"EDGE DATA SPLITTING SUMMARY")
        print(f"{'='*60}")
        print(f"Total unique network pairs: {len(unique_pairs)}")
        print(f"Successfully split: {successful_splits}")
        print(f"Failed: {failed_splits}")
        print(f"Output directory: {output_dir}")
        
        # Additional statistics
        if df['network_connection_type'].nunique() == 2:
            within_count = len(df[df['network_connection_type'] == 'within'])
            between_count = len(df[df['network_connection_type'] == 'between'])
            print(f"\nConnection type distribution:")
            print(f"  Within-network edges: {within_count}")
            print(f"  Between-network edges: {between_count}")
        
        # Check for any reverse pairs (e.g., both Aâ†’B and Bâ†’A exist)
        reverse_pairs = []
        for net1, net2 in unique_pairs:
            if (net2, net1) in unique_pairs and net1 != net2:
                if (net2, net1) not in reverse_pairs:  # Avoid double counting
                    reverse_pairs.append((net1, net2))
        
        if reverse_pairs:
            print(f"\nNote: Found {len(reverse_pairs)} bidirectional network pairs:")
            for net1, net2 in reverse_pairs[:5]:  # Show first 5
                print(f"  {net1} â†” {net2}")
            if len(reverse_pairs) > 5:
                print(f"  ... and {len(reverse_pairs) - 5} more")
        
        print(f"\n{'='*60}")
        
        return output_files

    def save_analysis_results(self, output_dir='results'):
        """
        Save analysis results to files.
        """
        Path(output_dir).mkdir(exist_ok=True)
        
        # Save nodes to remove (only if they have been set)
        if self.nodes_to_remove is not None:
            nodes_df = pd.DataFrame({
                'nodes_to_remove_1based': self.nodes_to_remove,
                'nodes_to_remove_0based': self.nodes_to_remove_0based
            })
            nodes_df.to_csv(f'{output_dir}/nodes_to_remove_matrix_{self.matrix_size}.csv', index=False)
            print(f"Saved nodes to remove for {self.matrix_size}x{self.matrix_size} matrix")
        
        # Save both possible node lists for reference
        nodes_164_df = pd.DataFrame({
            'nodes_to_remove_1based': self.nodes_to_remove_164,
            'nodes_to_remove_0based': [node - 1 for node in self.nodes_to_remove_164]
        })
        nodes_164_df.to_csv(f'{output_dir}/nodes_to_remove_164x164.csv', index=False)
        
        nodes_148_df = pd.DataFrame({
            'nodes_to_remove_1based': self.nodes_to_remove_148,
            'nodes_to_remove_0based': [node - 1 for node in self.nodes_to_remove_148]
        })
        nodes_148_df.to_csv(f'{output_dir}/nodes_to_remove_148x148.csv', index=False)
        
        # Save musical training data if available
        if self.behavioral_data is not None and 'F3' in self.behavioral_data.columns:
            musical_training = self.get_musical_training_data()
            musical_training.to_csv(f'{output_dir}/musical_training_F3.csv', index=True)
        
        print(f"Results saved to {output_dir}/ directory")

    def calculate_network_importance(self, wAdjMat, node_to_network=None, skip_nodes=None):
        """
        Calculate overall predictive importance for each network.
        
        Uses all edges for consistent calculations.
        """
        if node_to_network is None:
            node_to_network = self.create_node_to_network_mapping()
        
        if node_to_network is None:
            print("Error: Could not create node to network mapping")
            return None
        
        # Get nodes to skip
        if skip_nodes is None:
            skip_nodes = self.nodes_to_remove if self.nodes_to_remove else []
        
        unique_networks = list(set(node_to_network.values()))
        network_importance = {}
        
        for network in unique_networks:
            # Get nodes, excluding those to skip
            nodes = [n-1 for n, net in node_to_network.items() 
                    if net == network and n not in skip_nodes]
            
            # Within-network contribution - include all edges
            within_weights = []
            for idx1, n1 in enumerate(nodes):
                for n2 in nodes[idx1+1:]:
                    within_weights.append(wAdjMat[n1, n2])  # Include zeros
            
            # Between-network contribution (this network with all others)
            other_nodes = [n-1 for n, net in node_to_network.items() 
                          if net != network and n not in skip_nodes]
            between_weights = []
            for n1 in nodes:
                for n2 in other_nodes:
                    between_weights.append(wAdjMat[n1, n2])  # Include zeros
            
            within_weights = np.array(within_weights) if within_weights else np.array([])
            between_weights = np.array(between_weights) if between_weights else np.array([])
            
            network_importance[network] = {
                'within_contribution': np.sum(np.abs(within_weights)),
                'between_contribution': np.sum(np.abs(between_weights)),
                'total_contribution': np.sum(np.abs(within_weights)) + np.sum(np.abs(between_weights)),
                'within_integration': np.sum(within_weights),  # Positive = integration
                'between_integration': np.sum(between_weights),
                'within_n_edges': len(within_weights),
                'between_n_edges': len(between_weights),
                'within_mean_weight': np.mean(within_weights) if len(within_weights) > 0 else 0,
                'between_mean_weight': np.mean(between_weights) if len(between_weights) > 0 else 0,
                'within_mean_abs_weight': np.mean(np.abs(within_weights)) if len(within_weights) > 0 else 0,
                'between_mean_abs_weight': np.mean(np.abs(between_weights)) if len(between_weights) > 0 else 0
            }
        
        return network_importance

    def permutation_predictive_weights(self, wAdjMat, node_to_network, skip_nodes=None):
        """Permute node assignments and recalculate predictive patterns."""
        # Create a shuffled mapping of nodes to networks
        nodes = list(node_to_network.keys())
        shuffled_nodes = np.random.permutation(nodes)
        shuffled_mapping = {old: node_to_network[new] for old, new in zip(nodes, shuffled_nodes)}
        
        # Recalculate network patterns with shuffled assignments
        return self.analyze_network_predictive_patterns(wAdjMat, shuffled_mapping, skip_nodes)


    def run_permutation_testing(self, wAdjMat=None, n_permutations=5000, confidence_level=0.95):
        """
        Run permutation testing for network predictive patterns.
        
        Uses per-edge normalization and permutation-based confidence intervals
        to avoid selection bias and inflated effect sizes.
        """
        if wAdjMat is None:
            wAdjMat = self.wAdjMat
        
        if wAdjMat is None:
            print("Error: No weighted adjacency matrix loaded")
            return None
        
        # Set nodes to remove based on matrix size
        matrix_size = wAdjMat.shape[0]
        self._set_nodes_to_remove(matrix_size)
        skip_nodes = self.nodes_to_remove
        
        print(f"Matrix size: {matrix_size}x{matrix_size}")
        print(f"Skipping {len(skip_nodes)} nodes in network analysis")
        print(f"Including all edges (zeros and non-zeros) to prevent selection bias")
        
        # Create node to network mapping
        node_to_network = self.create_node_to_network_mapping()
        if node_to_network is None:
            return None
        
        # Get observed patterns
        observed_patterns = self.analyze_network_predictive_patterns(wAdjMat, node_to_network, skip_nodes)
        network_importance = self.calculate_network_importance(wAdjMat, node_to_network, skip_nodes)
        
        # Initialize permutation results - using per-edge metrics
        permutation_results = {key: {'integration_scores': [], 'mean_abs_weights': []} 
                            for key in observed_patterns.keys()}
        
        print(f"\nPerforming {n_permutations} permutations...")
        for p in range(n_permutations):
            if p % 1000 == 0:
                print(f"Permutation {p}/{n_permutations}")
            
            perm_patterns = self.permutation_predictive_weights(wAdjMat, node_to_network, skip_nodes)
            
            for key in observed_patterns.keys():
                if key in perm_patterns:
                    permutation_results[key]['integration_scores'].append(perm_patterns[key]['integration_score'])
                    # FIXED: Use per-edge metric instead of total sum
                    permutation_results[key]['mean_abs_weights'].append(perm_patterns[key]['mean_abs_weight'])
        
        # Calculate p-values and permutation-based confidence intervals
        p_values_integration = []
        p_values_strength = []
        network_pair_stats = []
        
        print(f"\nCalculating {confidence_level*100}% permutation-based confidence intervals...")
        
        for net_pair, observed in observed_patterns.items():
            perm_integration = np.array(permutation_results[net_pair]['integration_scores'])
            perm_strength = np.array(permutation_results[net_pair]['mean_abs_weights'])  # Per-edge metric
            
            # Proper two-tailed test for integration
            observed_abs = abs(observed['integration_score'])
            extreme_values = np.sum(np.abs(perm_integration) >= observed_abs)
            p_integration = extreme_values / n_permutations
            
            # Use per-edge strength for proper comparison
            p_strength = np.sum(perm_strength >= observed['mean_abs_weight']) / n_permutations
            
            # Use permutation-based confidence intervals instead of bootstrap
            alpha = 1 - confidence_level
            
            # Two-sided CI for integration
            integration_ci_lower = np.percentile(perm_integration, 100 * alpha / 2)
            integration_ci_upper = np.percentile(perm_integration, 100 * (1 - alpha / 2))
            
            # Two-sided CI for strength (though strength is always >= 0)
            strength_ci_lower = np.percentile(perm_strength, 100 * alpha / 2)
            strength_ci_upper = np.percentile(perm_strength, 100 * (1 - alpha / 2))
            
            # Calculate effect sizes with proper denominator handling
            integration_effect_size = (
                (observed['integration_score'] - np.mean(perm_integration)) / 
                (np.std(perm_integration) if np.std(perm_integration) > 0 else 1e-12)
            )
            
            strength_effect_size = (
                (observed['mean_abs_weight'] - np.mean(perm_strength)) / 
                (np.std(perm_strength) if np.std(perm_strength) > 0 else 1e-12)
            )
            
            p_values_integration.append(p_integration)
            p_values_strength.append(p_strength)
            
            network_pair_stats.append({
                'Network_Pair': net_pair,
                'N_Edges': observed['n_total'],
                'Integration_Score': observed['integration_score'],
                'Predictive_Strength_Total': observed['total_predictive_strength'],  # Keep for visualization
                'Predictive_Strength_Mean': observed['mean_abs_weight'],  # Used for statistics
                'Mean_Weight': observed['mean_weight'],
                'Mean_Abs_Weight': observed['mean_abs_weight'],
                'N_Positive': observed['n_positive'],
                'N_Negative': observed['n_negative'],
                'Segregation_Index': observed['segregation_index'],
                'P_Integration': p_integration,
                'P_Strength': p_strength,
                # Permutation-based confidence intervals
                'Integration_CI_Lower': integration_ci_lower,
                'Integration_CI_Upper': integration_ci_upper,
                'Strength_CI_Lower': strength_ci_lower,
                'Strength_CI_Upper': strength_ci_upper,
                # FIXED: Effect sizes using proper metrics
                'Integration_Effect_Size': integration_effect_size,
                'Strength_Effect_Size': strength_effect_size,
                # Permutation distribution statistics
                'Integration_Perm_Mean': np.mean(perm_integration),
                'Integration_Perm_Std': np.std(perm_integration),
                'Strength_Perm_Mean': np.mean(perm_strength),
                'Strength_Perm_Std': np.std(perm_strength),
                # Additional info for debugging
                'N_Zero_Edges': int(np.sum(observed['weights'] == 0)),
                'N_NonZero_Edges': int(np.sum(observed['weights'] != 0))
            })
        
        # FDR correction
        _, p_integration_fdr, _, _ = multipletests(p_values_integration, method='fdr_bh')
        _, p_strength_fdr, _, _ = multipletests(p_values_strength, method='fdr_bh')
        
        # Add FDR-corrected p-values and significance flags
        for i, stats in enumerate(network_pair_stats):
            stats['P_Integration_FDR'] = p_integration_fdr[i]
            stats['P_Strength_FDR'] = p_strength_fdr[i]
            stats['Sig_Integration'] = p_integration_fdr[i] < 0.05
            stats['Sig_Strength'] = p_strength_fdr[i] < 0.05
            
            # Add significance based on confidence intervals
            stats['Sig_Integration_CI'] = not (stats['Integration_CI_Lower'] <= 0 <= stats['Integration_CI_Upper'])
            stats['Sig_Strength_CI'] = stats['Strength_CI_Lower'] > 0
        
        print(f"\nPermutation-based confidence intervals calculated using {confidence_level*100}% level")
        print(f"Integration scores with CI excluding 0: {sum(1 for s in network_pair_stats if s['Sig_Integration_CI'])}")
        print(f"Strength scores with CI excluding 0: {sum(1 for s in network_pair_stats if s['Sig_Strength_CI'])}")
        
        # Print validation of fix
        print(f"\nVALIDATION:")
        total_zero_edges = sum(s['N_Zero_Edges'] for s in network_pair_stats)
        total_nonzero_edges = sum(s['N_NonZero_Edges'] for s in network_pair_stats)
        print(f"  Total zero edges included: {total_zero_edges}")
        print(f"  Total non-zero edges: {total_nonzero_edges}")
        print(f"  Proportion of zeros: {total_zero_edges / (total_zero_edges + total_nonzero_edges):.2%}")
        
        # Check for reasonable effect sizes (should be much lower now)
        max_effect_size = max(abs(s['Integration_Effect_Size']) for s in network_pair_stats)
        print(f"  Maximum absolute effect size: {max_effect_size:.3f} (should be < 5 after fix)")
        
        if max_effect_size > 10:
            print(f"  WARNING: Effect sizes still very large - check implementation!")
        else:
            print(f"  âœ“ Effect sizes look reasonable")
        
        return {
            'observed_patterns': observed_patterns,
            'network_importance': network_importance,
            'network_pair_stats': network_pair_stats,
            'permutation_results': permutation_results,
            'confidence_level': confidence_level
        }

    def _calculate_bootstrap_ci(self, weights, observed_statistic, confidence_level, statistic_type, n_bootstrap=1000):
        """
        Calculate bootstrap confidence intervals for network statistics.
        
        Parameters:
        -----------
        weights : numpy.ndarray
            Edge weights for this network pair
        observed_statistic : float
            The observed statistic value
        confidence_level : float
            Confidence level (e.g., 0.95 for 95% CI)
        statistic_type : str
            'integration' or 'strength'
        n_bootstrap : int
            Number of bootstrap samples
            
        Returns:
        --------
        tuple
            (ci_lower, ci_upper)
        """
        if len(weights) == 0:
            return observed_statistic, observed_statistic
        
        bootstrap_stats = []
        
        for _ in range(n_bootstrap):
            # Bootstrap resample with replacement
            bootstrap_weights = np.random.choice(weights, size=len(weights), replace=True)
            
            if statistic_type == 'integration':
                # Integration score is the sum of weights (can be positive or negative)
                bootstrap_stat = np.sum(bootstrap_weights)
            elif statistic_type == 'strength':
                # Strength is sum of absolute weights (always positive)
                bootstrap_stat = np.sum(np.abs(bootstrap_weights))
            else:
                raise ValueError("statistic_type must be 'integration' or 'strength'")
            
            bootstrap_stats.append(bootstrap_stat)
        
        bootstrap_stats = np.array(bootstrap_stats)
        bootstrap_mean = np.mean(bootstrap_stats)
        bias = observed_statistic - bootstrap_mean
        bootstrap_stats_corrected = bootstrap_stats + bias


        # Calculate percentile confidence intervals
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        ci_lower = np.percentile(bootstrap_stats_corrected, lower_percentile)
        ci_upper = np.percentile(bootstrap_stats_corrected, upper_percentile)
        
        return ci_lower, ci_upper

    def plot_network_integration_segregation(self, results, title="Network Integration/Segregation"):
        """Create circular network diagram showing integration/segregation patterns."""
        observed_patterns = results['observed_patterns']
        network_importance = results['network_importance']
        unique_networks = list(network_importance.keys())
        
        fig, ax = plt.subplots(figsize=(12, 12))
        
        # Arrange networks in circle
        n_networks = len(unique_networks)
        angles = np.linspace(0, 2*np.pi, n_networks, endpoint=False)
        
        # Calculate max values for scaling
        max_contribution = max([stats['total_contribution'] for stats in network_importance.values()] + [1])
        max_integration = max([abs(stats['within_integration']) for stats in network_importance.values()] + [1])
        
        # Plot networks as circles
        for i, network in enumerate(unique_networks):
            x, y = np.cos(angles[i]) * 5, np.sin(angles[i]) * 5
            
            # Size by total contribution
            size = network_importance[network]['total_contribution']
            radius = 0.3 + (size / max_contribution) * 0.7  # Scale between 0.3 and 1.0
            
            # Color by within-network integration
            within_int = network_importance[network]['within_integration']
            if within_int > 0:
                color = 'blue'
            else:
                color = 'red'
            alpha = 0.3 + 0.7 * (abs(within_int) / max_integration if max_integration > 0 else 0)
            
            circle = plt.Circle((x, y), radius=radius, 
                              facecolor=color, alpha=alpha,
                              edgecolor='black', linewidth=2)
            ax.add_patch(circle)
            ax.text(x, y, network, ha='center', va='center', fontsize=10, fontweight='bold')
        
        # Find max edge weight for scaling
        max_edge_weight = max([abs(stats['integration_score']) 
                              for stats in observed_patterns.values() 
                              if stats['integration_score'] != 0] + [1])
        
        # Plot connections between networks
        for (net_pair, stats) in observed_patterns.items():
            nets = net_pair.split('-')
            if len(nets) == 2 and nets[0] != nets[1] and stats['integration_score'] != 0:
                try:
                    i1 = unique_networks.index(nets[0])
                    i2 = unique_networks.index(nets[1])
                    
                    x1, y1 = np.cos(angles[i1]) * 5, np.sin(angles[i1]) * 5
                    x2, y2 = np.cos(angles[i2]) * 5, np.sin(angles[i2]) * 5
                    
                    # Color by integration/segregation
                    color = 'blue' if stats['integration_score'] > 0 else 'red'
                    width = 1 + 4 * (abs(stats['integration_score']) / max_edge_weight)
                    
                    ax.plot([x1, x2], [y1, y2], color=color, 
                           linewidth=width, alpha=0.6)
                except ValueError:
                    continue
        
        ax.set_xlim(-7, 7)
        ax.set_ylim(-7, 7)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f'{title}', fontsize=16)
        
        # Add legend
        blue_line = plt.Line2D([0], [0], color='blue', linewidth=3, label='Integration (+weights)')
        red_line = plt.Line2D([0], [0], color='red', linewidth=3, label='Segregation (-weights)')
        ax.legend(handles=[blue_line, red_line], loc='upper right')
        
        return fig
    
    def save_network_importance_details(self, wAdjMat, node_to_network=None, skip_nodes=None, 
                                   output_dir='results/network_importance'):
        """
        Save detailed edge-level data organized by individual networks.
        Creates two CSV files per network:
        - {network}_within.csv: All within-network edges
        - {network}_between.csv: All between-network edges (this network to all others)
        
        This matches the visualization in the Network Predictive Importance bar plot
        (blue = within, red = between).
        
        Parameters:
        -----------
        wAdjMat : numpy.ndarray
            Weighted adjacency matrix
        node_to_network : dict
            Node to network mapping
        skip_nodes : list
            Nodes to skip
        output_dir : str or Path
            Output directory for network-specific files
        """
        if node_to_network is None:
            node_to_network = self.create_node_to_network_mapping()
        
        if node_to_network is None:
            print("Error: Could not create node to network mapping")
            return None
        
        if skip_nodes is None:
            skip_nodes = self.nodes_to_remove if self.nodes_to_remove else []
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        unique_networks = list(set(node_to_network.values()))
        
        # Summary statistics for all networks
        network_summaries = []
        
        print(f"\nSaving network-specific predictive importance data...")
        print(f"Output directory: {output_dir}")
        
        for network in unique_networks:
            # Get nodes for this network
            network_nodes = [n-1 for n, net in node_to_network.items() 
                            if net == network and n not in skip_nodes]
            
            # Get all other nodes
            other_nodes = [n-1 for n, net in node_to_network.items() 
                        if net != network and n not in skip_nodes]
            
            # === WITHIN-NETWORK EDGES ===
            within_edges = []
            for idx1, n1 in enumerate(network_nodes):
                for n2 in network_nodes[idx1+1:]:  # Upper triangle only
                    w = wAdjMat[n1, n2]
                    within_edges.append({
                        'idx_1': n1 + 1,
                        'idx_2': n2 + 1,
                        'weight': w,
                        'network_1': network,
                        'network_2': network,
                        'connection_type': 'within'
                    })
            
            # === BETWEEN-NETWORK EDGES ===
            between_edges = []
            for n1 in network_nodes:
                for n2 in other_nodes:
                    # Identify which network the other node belongs to
                    other_net = node_to_network.get(n2 + 1, 'unknown')
                    w = wAdjMat[n1, n2]
                    between_edges.append({
                        'idx_1': n1 + 1,
                        'idx_2': n2 + 1,
                        'weight': w,
                        'network_1': network,
                        'network_2': other_net,
                        'connection_type': 'between'
                    })
            
            # Convert to DataFrames
            df_within = pd.DataFrame(within_edges)
            df_between = pd.DataFrame(between_edges)
            
            # Save files
            sanitized_name = network.replace(' ', '_').replace('/', '_')
            
            within_path = output_dir / f"{sanitized_name}_within.csv"
            between_path = output_dir / f"{sanitized_name}_between.csv"
            
            df_within.to_csv(within_path, index=False)
            df_between.to_csv(between_path, index=False)
            
            # Calculate summary statistics (matching calculate_network_importance)
            within_contribution = df_within['weight'].abs().sum() if len(df_within) > 0 else 0
            between_contribution = df_between['weight'].abs().sum() if len(df_between) > 0 else 0
            
            summary = {
                'network': network,
                'within_n_edges': len(df_within),
                'between_n_edges': len(df_between),
                'within_contribution': within_contribution,
                'between_contribution': between_contribution,
                'total_contribution': within_contribution + between_contribution,
                'within_mean_abs_weight': df_within['weight'].abs().mean() if len(df_within) > 0 else 0,
                'between_mean_abs_weight': df_between['weight'].abs().mean() if len(df_between) > 0 else 0,
                'within_integration': df_within['weight'].sum() if len(df_within) > 0 else 0,
                'between_integration': df_between['weight'].sum() if len(df_between) > 0 else 0
            }
            network_summaries.append(summary)
            
            print(f"  {network}:")
            print(f"    - Within: {len(df_within)} edges (contribution: {within_contribution:.3f}) → {within_path.name}")
            print(f"    - Between: {len(df_between)} edges (contribution: {between_contribution:.3f}) → {between_path.name}")
        
        # Save summary statistics (sorted by total contribution as in the bar plot)
        summary_df = pd.DataFrame(network_summaries)
        summary_df = summary_df.sort_values('total_contribution', ascending=False)
        summary_path = output_dir / 'network_importance_summary.csv'
        summary_df.to_csv(summary_path, index=False)
        
        print(f"\n{'='*60}")
        print(f"NETWORK IMPORTANCE SUMMARY")
        print(f"{'='*60}")
        print(f"Saved {len(unique_networks)} networks × 2 files (within/between)")
        print(f"Summary statistics: {summary_path}")
        print(f"\nTop 5 networks by total contribution:")
        for idx, row in summary_df.head(5).iterrows():
            print(f"  {row['network']}: {row['total_contribution']:.3f} "
                f"(within: {row['within_contribution']:.3f}, between: {row['between_contribution']:.3f})")
        
        return summary_df
    
    def load_structural_connectivity(self, filepath, matrix_key='avg_fc_minmax'):
        """
        Load structural connectivity matrix from .mat file.
        
        Parameters:
        -----------
        filepath : str
            Path to the .mat file containing structural connectivity
        matrix_key : str
            Key name in the .mat file (default: 'avg_fc')
            
        Returns:
        --------
        numpy.ndarray or None
            Structural connectivity matrix or None if failed
        """
        try:
            mat_data = scipy.io.loadmat(filepath)
            
            if matrix_key not in mat_data:
                print(f"Error: Key '{matrix_key}' not found in {filepath}")
                available_keys = [k for k in mat_data.keys() if not k.startswith('__')]
                print(f"Available keys: {available_keys}")
                return None
            
            struct_matrix = mat_data[matrix_key]
            
            # Convert sparse to dense if needed
            if sparse.issparse(struct_matrix):
                struct_matrix = struct_matrix.toarray()
            
            print(f"Loaded structural connectivity matrix: {struct_matrix.shape}")
            print(f"Matrix key used: '{matrix_key}'")
            
            return struct_matrix
            
        except Exception as e:
            print(f"Error loading structural connectivity from {filepath}: {e}")
            return None


        

    def calculate_network_segregation_index(self, struct_matrix, node_to_network=None, skip_nodes=None):
        """
        Calculate segregation index for each network using the formula:
        Segregation = (Zw - Zb) / Zw
        
        Where:
        - Zw = mean within-network connectivity
        - Zb = mean between-network connectivity
        
        Parameters:
        -----------
        struct_matrix : numpy.ndarray
            Structural connectivity matrix (FULL matrix, not filtered)
        node_to_network : dict
            Mapping of node indices to network names
        skip_nodes : list
            List of nodes to skip during analysis (same as in original code)
            
        Returns:
        --------
        dict
            Segregation index for each network
        """
        if node_to_network is None:
            node_to_network = self.create_node_to_network_mapping()
        
        if node_to_network is None:
            print("Error: Could not create node to network mapping")
            return None
        
        # Get nodes to skip (same approach as original code)
        if skip_nodes is None:
            skip_nodes = self.nodes_to_remove if self.nodes_to_remove else []
        
        unique_networks = list(set(node_to_network.values()))
        segregation_indices = {}
        
        print(f"Calculating segregation for {len(unique_networks)} networks")
        print(f"Structural matrix shape: {struct_matrix.shape}")
        print(f"Skipping {len(skip_nodes)} nodes: {skip_nodes}")
        
        for network in unique_networks:
            # Get nodes for this network, excluding nodes to skip
            # (same approach as analyze_network_predictive_patterns)
            network_nodes = [n-1 for n, net in node_to_network.items() 
                           if net == network and n not in skip_nodes]
            
            # Get all other nodes (not in this network, not in skip list)
            other_nodes = [n-1 for n, net in node_to_network.items() 
                          if net != network and n not in skip_nodes]
            
            if len(network_nodes) < 2:
                print(f"Warning: Network {network} has fewer than 2 nodes after skipping, skipping")
                continue
            
            # Calculate within-network connectivity (Zw)
            within_weights = []
            for i, node1 in enumerate(network_nodes):
                for node2 in network_nodes[i+1:]:  # Upper triangle only
                    if node1 < struct_matrix.shape[0] and node2 < struct_matrix.shape[1]:
                        within_weights.append(struct_matrix[node1, node2])
            
            # Calculate between-network connectivity (Zb)
            between_weights = []
            for node1 in network_nodes:
                for node2 in other_nodes:
                    if node1 < struct_matrix.shape[0] and node2 < struct_matrix.shape[1]:
                        between_weights.append(struct_matrix[node1, node2])
            
            if len(within_weights) == 0 or len(between_weights) == 0:
                print(f"Warning: Network {network} has no connections after skipping, skipping")
                continue
            
            # Calculate means
            Zw = np.mean(within_weights)
            Zb = np.mean(between_weights)
            
            # Calculate segregation index: (Zw - Zb) / Zw
            if Zw != 0:
                segregation_index = (Zw - Zb) / Zw
            else:
                segregation_index = 0
                print(f"Warning: Zero within-network connectivity for {network}")
            
            segregation_indices[network] = {
                'segregation_index': segregation_index,
                'within_mean': Zw,
                'between_mean': Zb,
                'within_n_edges': len(within_weights),
                'between_n_edges': len(between_weights)
            }
            
            print(f"{network}: Segregation = {segregation_index:.3f} (Zw={Zw:.3f}, Zb={Zb:.3f})")
        
        return segregation_indices

    def create_network_heatmaps(self, results, title="Network Predictive Analysis", 
                               struct_connectivity_path=None):
        """
        Create comprehensive heatmap visualizations.
        
        Parameters:
        -----------
        results : dict
            Results from network analysis
        title : str
            Title for the figure
        struct_connectivity_path : str or None
            Path to structural connectivity .mat file for segregation index calculation
            If None, uses the old segregation calculation
        """
        network_pair_stats = results['network_pair_stats']
        network_importance = results['network_importance']
        unique_networks = list(network_importance.keys())
        n_networks = len(unique_networks)
        
        # Create matrices for visualization
        integration_matrix = np.zeros((n_networks, n_networks))
        strength_matrix = np.zeros((n_networks, n_networks))
        segregation_matrix = np.zeros((n_networks, n_networks))
        significance_matrix = np.zeros((n_networks, n_networks))
        
        # Create network index mapping
        net_to_idx = {net: i for i, net in enumerate(unique_networks)}
        
        # Fill matrices
        for stats in network_pair_stats:
            nets = stats['Network_Pair'].split('-')
            if len(nets) == 2 and nets[0] in net_to_idx and nets[1] in net_to_idx:
                i, j = net_to_idx[nets[0]], net_to_idx[nets[1]]
                
                integration_matrix[i, j] = stats['Integration_Score']
                strength_matrix[i, j] = stats['Predictive_Strength_Total']
                segregation_matrix[i, j] = stats['Segregation_Index']
                significance_matrix[i, j] = 1 if stats['Sig_Integration'] else 0
                
                if i != j:  # Fill symmetric entries for between-network
                    integration_matrix[j, i] = stats['Integration_Score']
                    strength_matrix[j, i] = stats['Predictive_Strength_Total']
                    segregation_matrix[j, i] = stats['Segregation_Index']
                    significance_matrix[j, i] = 1 if stats['Sig_Integration'] else 0
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        fig.suptitle(f'{title}', fontsize=16, fontweight='bold')
        
        # 1. Integration vs Segregation scores
        im1 = axes[0,0].imshow(integration_matrix, cmap='RdBu_r', aspect='auto')
        axes[0,0].set_xticks(range(n_networks))
        axes[0,0].set_yticks(range(n_networks))
        axes[0,0].set_xticklabels(unique_networks, rotation=45, ha='right')
        axes[0,0].set_yticklabels(unique_networks)
        axes[0,0].set_title('Integration (+) vs Segregation (-) Score')
        
        # Add values as text
        for i in range(n_networks):
            for j in range(n_networks):
                if integration_matrix[i,j] != 0:
                    text_color = 'white' if abs(integration_matrix[i,j]) > np.max(np.abs(integration_matrix))*0.5 else 'black'
                    axes[0,0].text(j, i, f'{integration_matrix[i,j]:.3f}', 
                                 ha='center', va='center', color=text_color, fontsize=8)
        
        plt.colorbar(im1, ax=axes[0,0])
        
        # 2. Total predictive strength
        im2 = axes[0,1].imshow(strength_matrix, cmap='Reds', aspect='auto')
        axes[0,1].set_xticks(range(n_networks))
        axes[0,1].set_yticks(range(n_networks))
        axes[0,1].set_xticklabels(unique_networks, rotation=45, ha='right')
        axes[0,1].set_yticklabels(unique_networks)
        axes[0,1].set_title('Total Predictive Strength')
        
        # Add values as text
        for i in range(n_networks):
            for j in range(n_networks):
                if strength_matrix[i,j] != 0:
                    text_color = 'white' if strength_matrix[i,j] > np.max(strength_matrix)*0.5 else 'black'
                    axes[0,1].text(j, i, f'{strength_matrix[i,j]:.3f}', 
                                 ha='center', va='center', color=text_color, fontsize=10, fontweight='bold')
        
        plt.colorbar(im2, ax=axes[0,1])
        
        # 3. Network importance bar plot
        df_importance = pd.DataFrame(network_importance).T
        df_importance = df_importance.sort_values('total_contribution', ascending=True)
        
        y_pos = np.arange(len(df_importance))
        axes[1,0].barh(y_pos, df_importance['within_contribution'], 
                       label='Within-network', color='skyblue')
        axes[1,0].barh(y_pos, df_importance['between_contribution'], 
                       left=df_importance['within_contribution'],
                       label='Between-network', color='lightcoral')
        axes[1,0].set_yticks(y_pos)
        axes[1,0].set_yticklabels(df_importance.index)
        axes[1,0].set_xlabel('Predictive Contribution (sum of |weights|)')
        axes[1,0].set_title('Network Predictive Importance')
        axes[1,0].legend()
        
        # 4. Network Segregation Index
        if struct_connectivity_path is not None:
            # Load structural connectivity and calculate segregation indices
            struct_matrix = self.load_structural_connectivity(struct_connectivity_path)
            
            if struct_matrix is not None:
                # Use the same approach as the original code - full matrix with node skipping
                if struct_matrix.shape[0] in [164, 148]:
                    # Set nodes to remove based on matrix size
                    self._set_nodes_to_remove(struct_matrix.shape[0])
                    segregation_indices = self.calculate_network_segregation_index(struct_matrix)
                    
                    if segregation_indices is not None:
                        # Create bar plot of segregation indices
                        networks = list(segregation_indices.keys())
                        seg_values = [segregation_indices[net]['segregation_index'] for net in networks]
                        
                        # Sort by segregation index
                        sorted_data = sorted(zip(networks, seg_values), key=lambda x: x[1], reverse=True)
                        sorted_networks, sorted_values = zip(*sorted_data)
                        
                        y_pos = np.arange(len(sorted_networks))
                        bars = axes[1,1].barh(y_pos, sorted_values, color='lightgreen')
                        
                        # Color bars: positive = more segregated, negative = more integrated
                        for i, (bar, value) in enumerate(zip(bars, sorted_values)):
                            if value > 0:
                                bar.set_color('lightgreen')  # Segregated
                            else:
                                bar.set_color('lightcoral')  # Integrated
                        
                        axes[1,1].set_yticks(y_pos)
                        axes[1,1].set_yticklabels(sorted_networks)
                        axes[1,1].set_xlabel('Segregation Index ((Zw - Zb) / Zw)')
                        axes[1,1].set_title('Network Segregation Index\n(from Structural Connectivity)')
                        axes[1,1].axvline(x=0, color='black', linestyle='-', alpha=0.3)
                        
                        # Add value labels on bars
                        for i, value in enumerate(sorted_values):
                            axes[1,1].text(value + 0.01 if value >= 0 else value - 0.01, i, 
                                         f'{value:.3f}', va='center', 
                                         ha='left' if value >= 0 else 'right', fontsize=8)
                    else:
                        axes[1,1].text(0.5, 0.5, 'Error calculating\nsegregation indices', 
                                     ha='center', va='center', transform=axes[1,1].transAxes)
                        axes[1,1].set_title('Network Segregation Index (Error)')
                else:
                    axes[1,1].text(0.5, 0.5, f'Unsupported matrix size:\n{struct_matrix.shape}', 
                                 ha='center', va='center', transform=axes[1,1].transAxes)
                    axes[1,1].set_title('Network Segregation Index (Error)')
            else:
                axes[1,1].text(0.5, 0.5, 'Could not load\nstructural connectivity', 
                             ha='center', va='center', transform=axes[1,1].transAxes)
                axes[1,1].set_title('Network Segregation Index (Error)')
        else:
            # Fallback to old segregation calculation if no structural connectivity provided
            im4 = axes[1,1].imshow(segregation_matrix, cmap='RdPu', aspect='auto', vmin=0, vmax=1)
            axes[1,1].set_xticks(range(n_networks))
            axes[1,1].set_yticks(range(n_networks))
            axes[1,1].set_xticklabels(unique_networks, rotation=45, ha='right')
            axes[1,1].set_yticklabels(unique_networks)
            axes[1,1].set_title('Segregation Index (proportion negative weights)')
            
            # Add significance markers
            for i in range(n_networks):
                for j in range(n_networks):
                    if segregation_matrix[i,j] > 0:
                        text = f'{segregation_matrix[i,j]:.2f}'
                        if significance_matrix[i,j] == 1:
                            text += '*'
                        axes[1,1].text(j, i, text, ha='center', va='center', 
                                     color='white' if segregation_matrix[i,j] > 0.5 else 'black',
                                     fontsize=8)
            
            plt.colorbar(im4, ax=axes[1,1])
        
        plt.tight_layout()
        
        return fig

    def generate_report(self, results, behavior_name="behavior"):
        """
        Generate interpretable summary report with corrected metrics.
        
        Updated to use per-edge metrics and note the fix for selection bias.
        """
        network_pair_stats = results['network_pair_stats']
        network_importance = results['network_importance']
        confidence_level = results.get('confidence_level', 0.95)
        
        print("\n" + "="*80)
        print(f"NETWORK CONTRIBUTION TO {behavior_name.upper()} PREDICTION")
        print("Selection bias corrected by including all edges")
        print("="*80)
        
        # Top contributing networks
        print("\n1. MOST PREDICTIVE NETWORKS (by total contribution):")
        sorted_networks = sorted(network_importance.items(), 
                            key=lambda x: x[1]['total_contribution'], 
                            reverse=True)
        
        for network, stats in sorted_networks[:5]:
            print(f"\n   {network}:")
            print(f"   - Total contribution: {stats['total_contribution']:.3f}")
            print(f"   - Within-network: {stats['within_contribution']:.3f} ({stats['within_n_edges']} edges)")
            print(f"   - Between-network: {stats['between_contribution']:.3f} ({stats['between_n_edges']} edges)")
            print(f"   - Within-network mean |weight|: {stats['within_mean_abs_weight']:.6f}")
            
            if stats['within_n_edges'] > 0:
                if stats['within_integration'] > 0:
                    print(f"   - Within-network pattern: INTEGRATION (higher connectivity â†’ higher {behavior_name})")
                else:
                    print(f"   - Within-network pattern: SEGREGATION (lower connectivity â†’ higher {behavior_name})")
        
        # Significant network pairs with confidence intervals
        print(f"\n\n2. STATISTICALLY SIGNIFICANT NETWORK INTERACTIONS:")
        print(f"   (Using {confidence_level*100}% permutation-based confidence intervals and FDR correction)")
        print(f"   (Statistics now based on per-edge mean absolute weight to prevent selection bias)")
        
        significant_pairs = [s for s in network_pair_stats if s['Sig_Integration']]
        ci_significant_pairs = [s for s in network_pair_stats if s['Sig_Integration_CI']]
        
        if significant_pairs or ci_significant_pairs:
            # Combine lists and remove duplicates based on Network_Pair
            seen_pairs = set()
            all_significant = []
            
            for stats in significant_pairs + ci_significant_pairs:
                pair_name = stats['Network_Pair']
                if pair_name not in seen_pairs:
                    seen_pairs.add(pair_name)
                    all_significant.append(stats)
            
            # Sort by effect size
            sorted_sig_pairs = sorted(all_significant, 
                                    key=lambda x: abs(x['Integration_Effect_Size']), 
                                    reverse=True)
            
            for stats in sorted_sig_pairs[:10]:
                print(f"\n   {stats['Network_Pair']}:")
                print(f"   - Integration score: {stats['Integration_Score']:.3f}")
                print(f"   - {confidence_level*100}% CI: [{stats['Integration_CI_Lower']:.3f}, {stats['Integration_CI_Upper']:.3f}]")
                print(f"   - Effect size: {stats['Integration_Effect_Size']:.3f}")
                print(f"   - p_FDR = {stats['P_Integration_FDR']:.3f}")
                print(f"   - Mean |weight| per edge: {stats['Mean_Abs_Weight']:.6f}")
                print(f"   - Total edges (incl. zeros): {stats['N_Edges']}")
                print(f"   - Non-zero edges: {stats['N_NonZero_Edges']} ({stats['N_NonZero_Edges']/stats['N_Edges']:.1%})")
                
                # Determine significance method
                sig_methods = []
                if stats['Sig_Integration']:
                    sig_methods.append("FDR")
                if stats['Sig_Integration_CI']:
                    sig_methods.append("CI")
                print(f"   - Significant by: {', '.join(sig_methods)}")
                
                if stats['Integration_Score'] > 0:
                    print(f"   - Pattern: INTEGRATION (increased connectivity â†’ higher {behavior_name})")
                else:
                    print(f"   - Pattern: SEGREGATION (decreased connectivity â†’ higher {behavior_name})")
        else:
            print("   No network pairs showed significant integration/segregation after correction")
        
        # Summary of the correction
        print(f"\n\n3. SELECTION BIAS CORRECTION SUMMARY:")
        total_edges = sum(s['N_Edges'] for s in network_pair_stats)
        total_zero_edges = sum(s['N_Zero_Edges'] for s in network_pair_stats)
        total_nonzero_edges = sum(s['N_NonZero_Edges'] for s in network_pair_stats)
        
        print(f"   - Total edges analyzed (including zeros): {total_edges}")
        print(f"   - Zero-weight edges: {total_zero_edges} ({total_zero_edges/total_edges:.1%})")
        print(f"   - Non-zero edges: {total_nonzero_edges} ({total_nonzero_edges/total_edges:.1%})")
        print(f"   - Correction: All edges now included in permutation testing")
        print(f"   - Result: Effect sizes should be much more reasonable (< 5.0)")
        
        # Effect size validation
        max_effect_size = max(abs(s['Integration_Effect_Size']) for s in network_pair_stats)
        mean_effect_size = np.mean([abs(s['Integration_Effect_Size']) for s in network_pair_stats])
        print(f"   - Maximum |effect size|: {max_effect_size:.3f}")
        print(f"   - Mean |effect size|: {mean_effect_size:.3f}")
        
        if max_effect_size > 10:
            print(f"   - âš ï¸ WARNING: Effect sizes still very large!")
        else:
            print(f"   - âœ“ Effect sizes look reasonable")
        
        print("\n" + "="*80)

    def save_network_analysis_results(self, results, output_dir='results/network_analysis'):
        """
        Save network analysis results with corrected metrics and clear documentation.
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Save network pair statistics with fixed metrics
        df_stats = pd.DataFrame(results['network_pair_stats'])
        
        # Reorder columns for better readability - include new fixed columns
        column_order = [
            'Network_Pair', 'N_Edges', 'N_Zero_Edges', 'N_NonZero_Edges',
            'Integration_Score', 'Integration_CI_Lower', 'Integration_CI_Upper', 'Integration_Effect_Size',
            'Predictive_Strength_Total', 'Predictive_Strength_Mean', 'Strength_CI_Lower', 'Strength_CI_Upper', 'Strength_Effect_Size',
            'P_Integration', 'P_Integration_FDR', 'P_Strength', 'P_Strength_FDR',
            'Sig_Integration', 'Sig_Integration_CI', 'Sig_Strength', 'Sig_Strength_CI',
            'Mean_Weight', 'Mean_Abs_Weight', 'N_Positive', 'N_Negative', 'Segregation_Index',
            'Integration_Perm_Mean', 'Integration_Perm_Std', 'Strength_Perm_Mean', 'Strength_Perm_Std'
        ]
        
        # Reorder columns if they exist
        existing_columns = [col for col in column_order if col in df_stats.columns]
        remaining_columns = [col for col in df_stats.columns if col not in existing_columns]
        final_column_order = existing_columns + remaining_columns
        
        df_stats = df_stats[final_column_order]
        df_stats.to_csv(f'{output_dir}/network_pair_statistics.csv', index=False)
        print(f"Saved: {output_dir}/network_pair_statistics.csv")
        
        # Save network importance
        df_importance = pd.DataFrame(results['network_importance']).T
        df_importance.to_csv(f'{output_dir}/network_importance.csv')
        print(f"Saved: {output_dir}/network_importance.csv")
        
        # Create a summary of the correction
        confidence_level = results.get('confidence_level', 0.95)
        correction_summary = []
        
        for _, row in df_stats.iterrows():
            correction_summary.append({
                'Network_Pair': row['Network_Pair'],
                'Total_Edges': row['N_Edges'],
                'Zero_Edges': row['N_Zero_Edges'],
                'NonZero_Edges': row['N_NonZero_Edges'],
                'Percent_Zero': 100 * row['N_Zero_Edges'] / row['N_Edges'],
                'Integration_Score': row['Integration_Score'],
                'Effect_Size_Fixed': row['Integration_Effect_Size'],
                'Permutation_CI_Lower': row['Integration_CI_Lower'],
                'Permutation_CI_Upper': row['Integration_CI_Upper'],
                'Significant_FDR': row['Sig_Integration'],
                'Significant_Permutation_CI': row['Sig_Integration_CI']
            })
        
        df_fix_summary = pd.DataFrame(correction_summary)
        df_fix_summary.to_csv(f'{output_dir}/selection_bias_correction_summary.csv', index=False)
        print(f"Saved: {output_dir}/selection_bias_correction_summary.csv")
        
        # Save metadata with correction information
        metadata = {
            'version': 'Selection bias corrected',
            'correction_applied': 'All edges (including zeros) now included in analysis',
            'confidence_intervals': 'Permutation-based (not bootstrap)',
            'strength_metric': 'Per-edge mean absolute weight (not total sum)',
            'confidence_level': confidence_level,
            'total_network_pairs': len(df_stats),
            'significant_by_fdr': sum(df_stats['Sig_Integration']),
            'significant_by_permutation_ci': sum(df_stats['Sig_Integration_CI']),
            'max_effect_size': float(df_stats['Integration_Effect_Size'].abs().max()),
            'analysis_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open(f'{output_dir}/analysis_metadata.txt', 'w') as f:
            f.write("BRAIN NETWORK ANALYSIS - SELECTION BIAS CORRECTED\n")
            f.write("="*60 + "\n\n")
            f.write("CRITICAL BUG CORRECTED:\n")
            f.write("- Previous version dropped zero-weight edges (if w != 0)\n")
            f.write("- This created selection bias inflating effect sizes\n")
            f.write("- Corrected version includes ALL edges for consistent comparison\n")
            f.write("- Uses permutation-based CIs instead of bootstrap\n")
            f.write("- Uses per-edge metrics for proper normalization\n\n")
            for key, value in metadata.items():
                f.write(f"{key}: {value}\n")
        
        print(f"Saved: {output_dir}/analysis_metadata.txt")
        print(f"\nNetwork analysis results saved to {output_dir}/")
        print(f"Key change: All edges (including zeros) now included to prevent selection bias")
          
    
    def analyze_network_coverage(self, matrix_size=None):
        """Analyze which nodes will be removed from the connectivity matrix.
        Note: The network assignment file already has these nodes removed."""
        if self.network_assignment is None:
            print("Network assignment not loaded")
            return
            
        if matrix_size:
            self._set_nodes_to_remove(matrix_size)
        elif self.nodes_to_remove is None:
            print("Matrix size not set")
            return
            
        print(f"\nNetwork Coverage Analysis ({self.matrix_size}x{self.matrix_size} matrix):")
        print("Note: Showing which nodes will be removed from the connectivity matrix.")
        print("The network assignment file already has these nodes removed.")
        
        # Convert nodes to index base used in network assignment
        if self.network_index_base == 0:
            nodes_to_remove = self.nodes_to_remove_0based
        else:
            nodes_to_remove = self.nodes_to_remove
            
        # This analysis is informational only - showing what would be removed
        total_nodes_mentioned = 0
        for network in self.network_assignment.columns:
            network_nodes = self.network_assignment[network].dropna().astype(int).tolist()
            # These nodes are already post-removal in the assignment file
            total_nodes_mentioned += len(network_nodes)
            print(f"\n{network} network: {len(network_nodes)} nodes in filtered assignment")
        
        print(f"\nTotal nodes in filtered assignment: {total_nodes_mentioned}")
        print(f"Expected matrix size after removal: {self.matrix_size - len(self.nodes_to_remove)}x{self.matrix_size - len(self.nodes_to_remove)}")
        print(f"\nNote: The network assignment should have approximately {self.matrix_size - len(self.nodes_to_remove)} total nodes")

    def get_musical_training_data(self):
        """
        Extract Musical Training Index (F3) data.
        
        Returns:
        --------
        pandas.Series
            Musical Training Index values
        """
        if self.behavioral_data is None:
            print("Error: Behavioral data not loaded. Call load_behavioral_data() first.")
            return None
            
        if 'F3' not in self.behavioral_data.columns:
            print("Error: F3 column not found in behavioral data")
            return None
            
        return self.behavioral_data['F3']

    def plot_musical_training_distribution(self, save_path='results/F3_distribution.pdf'):
        """
        Plot distribution of Musical Training Index values.
        """
        musical_training = self.get_musical_training_data()
        
        if musical_training is None:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Histogram
        musical_training.dropna().hist(bins=20, ax=ax1, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_title('Musical Training Index (F3) Distribution')
        ax1.set_xlabel('F3 Score')
        ax1.set_ylabel('Frequency')
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        musical_training.dropna().plot(kind='box', ax=ax2, color='lightcoral')
        ax2.set_title('Musical Training Index (F3) Box Plot')
        ax2.set_ylabel('F3 Score')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        plt.close(fig)
        
        # Print statistics
        print("\nMusical Training Index (F3) Statistics:")
        print(musical_training.describe())
        print(f"Missing values: {musical_training.isna().sum()}")

    def create_connectivity_analysis_template(self, matrix_size=164):
        """
        Show what filtering would do for a given matrix size.
        
        Parameters:
        -----------
        matrix_size : int
            Size of the connectivity matrix (164 or 148)
        """
        # Validate matrix size
        if matrix_size not in [164, 148]:
            raise ValueError(f"Unsupported matrix size: {matrix_size}. Supported sizes are 164 and 148.")
        
        # Set nodes to remove based on matrix size
        self._set_nodes_to_remove(matrix_size)
        
        # Calculate resulting matrix size
        resulting_size = matrix_size - len(self.nodes_to_remove)
        
        print(f"Matrix filtering analysis for {matrix_size}x{matrix_size} matrix:")
        print(f"Original size: {matrix_size}x{matrix_size}")
        print(f"Nodes to remove: {len(self.nodes_to_remove)}")
        print(f"Resulting size: {resulting_size}x{resulting_size}")
        
        return resulting_size

    def save_analysis_results(self, output_dir='results'):
        """
        Save analysis results to files.
        """
        Path(output_dir).mkdir(exist_ok=True)
        
        # Save nodes to remove (only if they have been set)
        if self.nodes_to_remove is not None:
            nodes_df = pd.DataFrame({
                'nodes_to_remove_1based': self.nodes_to_remove,
                'nodes_to_remove_0based': self.nodes_to_remove_0based
            })
            nodes_df.to_csv(f'{output_dir}/nodes_to_remove_matrix_{self.matrix_size}.csv', index=False)
            print(f"Saved nodes to remove for {self.matrix_size}x{self.matrix_size} matrix")
        
        # Save both possible node lists for reference
        nodes_164_df = pd.DataFrame({
            'nodes_to_remove_1based': self.nodes_to_remove_164,
            'nodes_to_remove_0based': [node - 1 for node in self.nodes_to_remove_164]
        })
        nodes_164_df.to_csv(f'{output_dir}/nodes_to_remove_164x164.csv', index=False)
        
        nodes_148_df = pd.DataFrame({
            'nodes_to_remove_1based': self.nodes_to_remove_148,
            'nodes_to_remove_0based': [node - 1 for node in self.nodes_to_remove_148]
        })
        nodes_148_df.to_csv(f'{output_dir}/nodes_to_remove_148x148.csv', index=False)
        
        # Save musical training data if available
        if self.behavioral_data is not None and 'F3' in self.behavioral_data.columns:
            musical_training = self.get_musical_training_data()
            musical_training.to_csv(f'{output_dir}/musical_training_F3.csv', index=True)
        
        print(f"Results saved to {output_dir}/ directory")



# usage script
def main():
    """
    Main analysis pipeline for real data with network connectivity analysis.
    """
    # set output path directory
    OUTPUT_DIR = Path("results/network_statistics")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Brain Network Analysis Tool")
    print("=" * 40)
    
    analyzer = BrainNetworkAnalyzer()
    
    # Load data with explicit index base specification
    print("\n1. Loading behavioral data...")
    analyzer.load_behavioral_data('data/behaviour/behavioural_covariates.SC_225.csv')
    
    print("\n2. Loading network assignment...")
    print("Note: This file already has nodes removed and matches the filtered matrix size")
    analyzer.load_network_assignment('data/network_assignment/mapping_destrieux_yeo_SubC.csv', index_base=1)
    
    # Load and analyze the actual NBSPredict results
    print("\n4. Loading NBSPredict results...")
    # UPDATE THIS PATH to your NBSPredict output file
    matrix_path = 'results/nbs_predict/NBSPredict.mat'

    # Create results directory if it doesn't exist
    Path('results').mkdir(exist_ok=True)
    
    if Path(matrix_path).exists():
        print(f"Found NBSPredict results at: {matrix_path}")
        
        # Load the weighted adjacency matrix
        matrix, _ = analyzer.load_results_matrix(matrix_path, 'NBSPredict.results.svmR.wAdjMat')
        
        if matrix is None:
            # Try alternative paths if the first one fails
            print("\nTrying alternative matrix paths...")
            alt_paths = [
                'NBSPredict.results.svmR.wAdjMat',
                'NBSPredict.results.wAdjMat'
            ]
            for alt_path in alt_paths:
                matrix, _ = analyzer.load_results_matrix(matrix_path, alt_path)
                if matrix is not None:
                    print(f"Successfully loaded matrix using: {alt_path}")
                    break
    if matrix is not None:
        print(f"\n5. Matrix shape: {matrix.shape}")
        
        # Save the extracted matrix to a .mat file
        print("\n5a. Saving extracted matrix to .mat format...")
        analyzer.save_matrix_to_mat(
            output_path=OUTPUT_DIR / 'extracted_wAdjMat.mat',
            variable_name='wAdjMat'
        )
        
        if matrix is not None:
            print(f"\n5. Matrix shape: {matrix.shape}")
            
            # Run the network connectivity analysis (no filtering needed)
            print("\n6. Running network connectivity analysis with permutation testing...")
            print("Note: Nodes specified in removal list will be skipped during analysis")
            results = analyzer.run_permutation_testing(matrix, n_permutations=5000)
            
            if results is not None:

                # Create visualizations
                print("\n6b. Printing edge level data...")

                analyzer.save_edge_level_data(matrix, output_path=OUTPUT_DIR / 'edge_level_data.csv')

                # Split edge data by network pairs
                split_results = analyzer.split_edge_data_by_network_pairs(
                    edge_data_path=OUTPUT_DIR / 'edge_level_data.csv',
                    output_dir=OUTPUT_DIR / 'network_pairs'
                )

                print("\n6d. Saving network-specific importance data...")
                network_summaries = analyzer.save_network_importance_details(
                    matrix, 
                    output_dir=OUTPUT_DIR / 'network_importance'
                )

                # Create visualizations
                print("\n7. Creating visualizations...")
                
                # Circular network plot
                fig1 = analyzer.plot_network_integration_segregation(results, 
                                                                    "Musical Training (F3) - Network Integration/Segregation")
                fig1.savefig(OUTPUT_DIR / 'F3_network_circular.pdf', bbox_inches='tight')
                plt.close(fig1)
                print("Saved: F3_network_circular.pdf")
                
                # Heatmaps
                
                # Heatmaps (with structural connectivity for segregation index)
                struct_connectivity_path = 'data/connectome/structural_connectome_subcortical_musicophilia_225_log_minmax_avg'
                fig2 = analyzer.create_network_heatmaps(results, 
                                       "Musical Training (F3) - Network Predictive Analysis",
                                       struct_connectivity_path=struct_connectivity_path)

                fig2.savefig(OUTPUT_DIR / 'F3_network_heatmaps.pdf', bbox_inches='tight')
                plt.close(fig2)
                print("Saved: F3_network_heatmaps.pdf")
                
                # Generate report
                print("\n8. Generating report...")
                analyzer.generate_report(results, 'Musical Training (F3)')
                
                # Save results
                print("\n9. Saving results...")
                analyzer.save_network_analysis_results(results, OUTPUT_DIR)
            else:
                print("Error: Network analysis failed")
        else:
            print("Error: Could not load weighted adjacency matrix from any known path")
            print("Please check the NBSPredict structure")
    else:
        print(f"NBSPredict results not found at: {matrix_path}")
        print("Please check the path and ensure the file exists")
    
    # Musical training distribution (optional)
    print("\n10. Musical Training Index Analysis...")
    if analyzer.behavioral_data is not None:
        analyzer.plot_musical_training_distribution(OUTPUT_DIR / 'F3_distribution.pdf')
    
        # Add correlation analysis - THIS IS THE NEW ADDITION
        print("\n11. Musical Behavior Partial Correlations (controlling for Age & Gender)...")
        correlation_results = analyzer.plot_musical_behavior_correlations(OUTPUT_DIR / 'musical_behavior_correlations.pdf')
    

    # Save basic results
    print("\n12. Saving basic analysis results...")
    analyzer.save_analysis_results(OUTPUT_DIR)
    
    print("\nAnalysis complete!")
    
    return analyzer


# Usage function for network connectivity analysis
def analyze_network_connectivity(analyzer, matrix_path, behavior_name='behavior', 
                                struct_connectivity_path='data/connectome/structural_connectome_subcortical_musicophilia_225_log_minmax_avg.mat'):
    """
    Perform complete network connectivity analysis with permutation testing.
    
    Parameters:
    -----------
    analyzer : BrainNetworkAnalyzer
        Initialized analyzer object
    matrix_path : str
        Path to the .mat file containing weighted adjacency matrix
    behavior_name : str
        Name of the behavior being predicted
    struct_connectivity_path : str
        Path to the structural connectivity .mat file for segregation index calculation
        
    Returns:
    --------
    dict
        Results dictionary containing all analysis outputs
    """
    print(f"\n{'='*60}")
    print(f"NETWORK CONNECTIVITY ANALYSIS: {behavior_name}")
    print(f"{'='*60}")
    
    # Create results directory if it doesn't exist
    Path('results').mkdir(exist_ok=True)
    
    # Load the weighted adjacency matrix
    print("\n1. Loading weighted adjacency matrix...")
    matrix, _ = analyzer.load_results_matrix(matrix_path, 'NBSPredict.results.svmR.wAdjMat')
    
    if matrix is None:
        print("Error: Could not load matrix")
        return None
    
    print(f"Matrix shape: {matrix.shape}")
    
    # Run permutation testing (no filtering needed)
    print("\n2. Running permutation testing...")
    print("Note: Nodes specified in removal list will be skipped during analysis")
    results = analyzer.run_permutation_testing(matrix, n_permutations=5000)
    
    if results is None:
        print("Error: Permutation testing failed")
        return None
    
    # Generate visualizations
    print("\n3. Creating visualizations...")
    
    # Clean behavior name for filenames
    clean_name = behavior_name.replace('/', '_').replace(' ', '_')
    
    # Circular network plot
    fig1 = analyzer.plot_network_integration_segregation(results, 
                                                        f"{behavior_name} - Network Integration/Segregation")
    fig1.savefig(f'results/{clean_name}_network_circular.pdf', bbox_inches='tight')
    plt.close(fig1)
    print(f"Saved: results/{clean_name}_network_circular.pdf")
    
    # Heatmaps (with structural connectivity for segregation index)
    fig2 = analyzer.create_network_heatmaps(results, 
                                           f"{behavior_name} - Network Predictive Analysis",
                                           struct_connectivity_path=struct_connectivity_path)
    fig2.savefig(f'results/{clean_name}_network_heatmaps.pdf', bbox_inches='tight')
    plt.close(fig2)
    print(f"Saved: results/{clean_name}_network_heatmaps.pdf")
    
    # Generate report
    print("\n4. Generating report...")
    analyzer.generate_report(results, behavior_name)
    
    # Save results
    print("\n5. Saving results...")
    analyzer.save_network_analysis_results(results, f'results/{clean_name}_network_analysis')
    
    return results


# Usage function for custom matrices
def filter_weighted_matrix(connectivity_matrix, analyzer):
    """
    Function to filter a weighted connectivity matrix.
    
    Parameters:
    -----------
    connectivity_matrix : numpy.ndarray
        Your weighted connectivity matrix from Results
    analyzer : BrainNetworkAnalyzer
        Initialized analyzer object
        
    Returns:
    --------
    tuple
        (filtered_matrix, valid_indices)
    """
    filtered_matrix, valid_indices = analyzer.remove_nodes_from_matrix(connectivity_matrix)
    
    print(f"Original matrix shape: {connectivity_matrix.shape}")
    print(f"Filtered matrix shape: {filtered_matrix.shape}")
    print(f"Nodes removed: {len(analyzer.nodes_to_remove)}")
    
    return filtered_matrix, valid_indices


if __name__ == "__main__":
    # Run main analysis with actual network connectivity analysis
    analyzer = main()
    
    # Additional analyses for other behaviors if files exist
    print("\n" + "="*60)
    print("CHECKING FOR ADDITIONAL NBSPREDICT RESULTS")
    print("="*60)
    
    print("\n" + "="*60)
    print("ALL ANALYSES COMPLETE")
    print("="*60)
    print("\nResults saved in:")
    print("- results/F3_distribution.pdf")
    print("- results/F3_network_circular.pdf")
    print("- results/F3_network_heatmaps.pdf")
    print("- results/F3_network_analysis/")
    print("  - network_pair_statistics.csv")
    print("  - network_importance.csv")
    print("\nCheck the console output above for the detailed statistical report.")