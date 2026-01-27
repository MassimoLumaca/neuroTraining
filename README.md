# Decoding Musical Training from Subcortical White-Matter Architecture in the General Population

## Overview

This repository contains analysis code and documentation for a large-scale neuroimaging study investigating the neural signatures of musical training in the general population. Unlike traditional expert-versus-novice comparisons, we applied prediction-based machine learning to structural brain connectivity in 225 adults with none-to-moderate musical experience, revealing that subcortical white-matter pathways — particularly corticothalamic and cortico-basal ganglia circuits — not only encode accumulated training but also moderate how effectively that training translates into perceptual skill.

The pipeline post-processes and analyzes outputs from [NBS-Predict](https://www.nitrc.org/projects/nbspredict) (Network-Based Statistic Predict), a prediction-based extension of Network-Based Statistics that identifies generalizable neuroimaging biomarkers through cross-validated machine learning. NBS-Predict itself is an external tool and is not included in this repository.

**NBS-Predict reference:**
Serin, E., Zalesky, A., Matory, A., Walter, H., & Kruschwitz, J. D. (2021). *NBS-Predict: A prediction-based extension of the network-based statistic*. NeuroImage, 244, 118625.

## Features

- Log-transform for structural connectivity matrices
- Network-level statistical analysis with permutation testing on NBSPredict output
- Partial correlation analysis between network connectivity and behavior
- Mediation analysis framework

## Prerequisites

### Software Requirements

- **MATLAB** (2016b or newer)
  - Statistics and Machine Learning Toolbox
  - Parallel Computing Toolbox (optional, for faster processing)
  - NBS-Predict toolbox ([installation guide](https://github.com/eminSerin/NBS-Predict))

- **Python** (3.7+)
  - See `requirements.txt` for package dependencies

- **R** (4.0+)
  - Required packages: see mediation script for details

### Data Requirements

The pipeline expects the following data structure:

```
data/
├── connectome/
│   └── structural_connectome_subcortical_*.mat
├── behaviour/
│   └── behavioural_covariates.SC_*.csv
└── network_assignment/
    └── mapping files 
```

See `data/README.md` for detailed data format specifications.

## Installation

1. Clone this repository:
```bash
git clone https://github.com/MassimoLumaca/neuroTraining.git
cd neuroTraining
```

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Install NBS-Predict toolbox ([installation guide](https://github.com/eminSerin/NBS-Predict)) and add to MATLAB path

4. Install required R packages (see `scripts/mediation/mediation_moderation.R`)

## Quick Start

### Basic Workflow

The analysis pipeline consists of 6 main steps:

1. **Data Preparation** - Extract and transform connectivity matrices
2. **Prediction Analysis** - Run NBS-Predict regression
3. **Network Statistics** - Analyze network-level connectivity patterns
4. **Partial Correlations** - Correlate network connectivity with behavior (optional)
5. **Feature Extraction** - Extract connectivity features for mediation/moderation
6. **Mediation Analysis** - Test mediation/moderation models

See the [Detailed Workflow](#detailed-workflow) section below for step-by-step instructions.

## Detailed Workflow

### Step 1: Data Preparation

**Script:** `scripts/preprocessing/unpack_connectome_log_transformation.m`

This script extracts individual subject connectivity matrices and applies log-transformation. It also prepares the design matrix. The log-transformed matrices and design matrix are fed into the NBS-Predict pipeline.

**Configuration:**

For structural connectivity analysis (cortical + subcortical):
```matlab
srcFile = fullfile('data', 'connectome', 'structural_connectome_subcortical_musicophilia_225.mat');
covarCSV = fullfile('data', 'behaviour', 'behavioural_covariates.SC_225.csv');
brainRegionsFile = 'BrainRegionsSubC.csv';  % 164x164 with subcortical
```

**What it does:**
- Extracts individual connectivity matrices from group 3D connectome
- Applies log-transformation to structural data (preserving zeros and symmetry)
- Saves matrices to `matrices/subject_XXX.mat`
- Creates group-average connectivity files for network statistics
- Builds design matrix (`design.mat`) with outcome variable and covariates

**Important:** Modify the script to specify:
- Your dependent variable (e.g., F3, TotalMETScore)
- Covariates (e.g., Age, Gender, eITV)

**Run in MATLAB:**
```matlab
run scripts/preprocessing/unpack_connectome_log_transformation.m
```

---

### Step 2: NBS-Predict Analysis

**Script:** NBS-Predict GUI (MATLAB toolbox)

Launch NBS-Predict:
```matlab
start_NBSPredict
```

**Configuration in GUI:**

**Data Panel:**
- Correlation Matrices: Select `matrices/` directory
- Brain Regions: Select `config/BrainRegionsSubC.csv` 

**Models Panel:**
- Design Matrix: Select `design.mat`
- Contrast: Specify contrast vector (e.g., `[0, 1, 0, 0, 0]` for main predictor)
- ML Models: Choose algorithm or "Auto (optimize models)"

**Advanced Options:**
- K-Fold: 10
- Repeated CV: 10 repetitions
- P-value: 0.01 
- Seed: Set for reproducibility (-1 for random)
- Permutation: Enable for significance testing (N=1000)
- Metric: R², Correlation, RMSE
- Scaling: Min-Max Scaler
- CPU Cores: -1 for all cores
- Hyperparameter Optimization (Grid Search 5 steps)

**Output:**
Results saved to `results/nbs_predict/NBSPredict.mat`

This file contains:
- Prediction performance metrics
- Weighted adjacency matrix (`scaledWAdjMat`) with predictive weights
- Subnetworks of significant connections
- Cross-validation results

---

### Step 3: Network-Level Statistical Analysis

**Script:** `scripts/analysis/network_statistics.py`

Analyzes connectivity patterns in terms of between-network and within-network connectivity using nonparametric permutation testing.

**Configuration:**

At the beginning of the script, set:
```python
# Path to NBSPredict results
matrix_path = 'results/nbs_predict/NBSPredict.mat'

# Group-average connectivity (for segregation index)
avg_connectivity_path = 'data/connectome/structural_connectome_subcortical_musicophilia_225_log_avg.mat'

# Behavioral data
behavioral_csv = 'data/behaviour/behavioural_covariates.SC_225.csv'

# Network mappings
mapping_csv = 'config/mapping_destrieux_yeo_SubC.csv'
```

**What it does:**
- Removes nodes without network assignment (following Genc et al. 2024)
- Calculates network segregation indices
- Performs permutation tests for network pair connectivity
- Tests both between-network and within-network connections

**Output:**
- `results/network_statistics/network_pair_statistics.csv`
- `results/network_statistics/network_pairs/` - Node indices for each network interaction
- Network assignment mapping: `data/network_assignment/node_to_network_mapping.csv`
- Visualization figures in `results/network_statistics/figures/`

**Run:**
```bash
python scripts/analysis/network_statistics.py
```

---

### Step 4: Partial Correlation Analysis (Optional)

**Script:** `scripts/analysis/network_pairs_behaviour_correlations.py`

Creates partial correlation plots between mean structural connectivity of network pairs and behavioral variables, correcting for covariates.

**Configuration:**
```python
DEPENDENT_VARIABLE = 'F3'  # or 'TotalMETScore', etc.
CONNECTION_FILTER_PERCENTAGE = 15  # Top % of strongest connections
```

**What it does:**
- Extracts mean connectivity for each network pair
- Computes partial correlations controlling for Age, Gender, eITV
- Generates correlation plots with statistics

**Output:**
- Partial correlation plots in `results/network_correlations/figures/`
- `results/network_correlations/correlation_summary.csv`
- Filtered connection indices in `results/network_correlations/filtered_connections/`

**Run:**
```bash
python scripts/analysis/network_pairs_behaviour_correlations.py
```

---

### Step 5: Feature Extraction for Mediation

**Script:** `scripts/analysis/extract_connectivity_features.py`

Extracts connectivity features for mediation analysis.

**Configuration:**
```python
extract_connectivity_features(percentile=100)  # Filter percentage
```

**What it does:**
- Creates design matrix with all subjects' connectivity features
- Filters connections based on predictive strength (percentile)
- Includes behavioral variables and covariates

**Output:**
- `results/connectivity_features/connectivity_mediation_features.csv` - Ready for R mediation analysis
- `results/connectivity_features/filtered_connections/` - Connection indices used

**Run:**
```bash
python scripts/analysis/extract_connectivity_features.py
```

---

### Step 6: Mediation Analysis

**Script:** `scripts/mediation/mediation_moderation.R`

Performs mediation analysis to test whether connectivity mediates behavioral relationships.

**Input:**
- `results/connectivity_features/connectivity_mediation_features.csv` (from Step 5)

**What it does:**
- Tests mediation models with bootstrap confidence intervals
- Performs indirect effect significance testing
- Compares alternative model specifications

**Output:**
- `results/mediation/`
  - `comprehensive_theoretical_results.txt`
  - `refined_model_comparison.csv`
  - Model fit statistics and path coefficients

**Run in R:**
```r
source('scripts/mediation/mediation_moderation.R')
```

---

## File Structure

```
neuroTraining/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git exclusions
│
├── config/                            # Configuration files
│   ├── BrainRegionsSubC_abbreviation.csv  # Region abbreviations (164 regions)
│   └── mapping_destrieux_yeo_SubC.csv     # Yeo network assignments
│
├── scripts/                           # Analysis scripts
│   ├── preprocessing/
│   │   └── unpack_connectome_log_transformation.m
│   ├── analysis/
│   │   ├── network_statistics.py
│   │   ├── network_pairs_behaviour_correlations.py
│   │   └── extract_connectivity_features.py
│   └── mediation/
│       └── mediation_moderation.R
│
├── data/                              # Data directory (contents gitignored)
│   ├── README.md
│   ├── connectome/
│   ├── behaviour/
│   └── network_assignment/
│       └── mappings_destrieux_yeo.xlsx
│
└── Results/                           # Analysis outputs (contents gitignored)
    ├── README.md
    ├── nbs_predict/                   # NBS-Predict outputs
    ├── network_statistics/            # Network-level statistics
    ├── network_correlations/          # Behavioral correlations
    ├── connectivity_features/         # Features for mediation
    └── mediation/                     # Mediation analysis results
```

## Key Concepts

### Connectivity Matrices

**Structural Connectivity:**
- Entries in raw matrices represents Fibre Bundle Capacity, or "FBC"
- These matrices are log-transformed (zeros preserved, symmetry maintained)


### Predictive Weights

The `scaledWAdjMat` in NBSPredict results contains **predictive weights**, not raw connectivity values:
- Non-zero entries: Connections that predict the behavioral variable
- Positive weights: Stronger connectivity predicts higher behavioral scores
- Negative weights: Stronger connectivity predicts lower behavioral scores
- Weight magnitude: Strength of the predictive relationship

### Network Assignments

Brain regions are assigned to intrinsic functional networks based on the Yeo 7-network parcellation:
- Visual
- Somatomotor
- Dorsal Attention
- Ventral Attention
- Limbic
- Frontoparietal
- Default Mode
- Subcortical 

## Troubleshooting

### Common Issues

**MATLAB memory errors:**
- Reduce number of CPU cores
- Process smaller subnetworks
- Increase MATLAB memory limit

**Python dependency conflicts:**
- Use virtual environment: `python -m venv venv`
- Install packages in order listed in `requirements.txt`

**Design matrix dimension mismatch:**
- Verify subject count matches between connectome and behavioral data
- Check for missing subjects in behavioral CSV

**NBS-Predict not finding matrices:**
- Ensure matrices are in `.mat` format
- Check that brain regions file matches matrix dimensions

### Best Practices

- Always set a random seed for reproducibility
- Use cross-validated confound regression in NBS-Predict
- Report both full and thresholded networks
- Validate results with permutation testing (1000+ permutations)
- Document all parameter choices

## Citation

If you use this pipeline or NBS-Predict in your research, please cite:

Serin, E., Zalesky, A., Matory, A., Walter, H., & Kruschwitz, J. D. (2021). NBS-Predict: A prediction-based extension of the network-based statistic. *NeuroImage*, 244, 118625.

## Support

For NBS-Predict specific issues:
- GitHub: https://github.com/eminSerin/NBS-Predict/issues
- Email: emin.serin@charite.de

For this pipeline:
- Open an issue in this repository

## License

This work is licensed under a [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/). See [LICENSE](LICENSE) for details.

---

**Note:** This pipeline processes sensitive neuroimaging data. Always ensure appropriate ethical approval and data sharing agreements before publishing or sharing data.
