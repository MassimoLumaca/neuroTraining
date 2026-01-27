% unpack_connectomes.m
% -------------------------------------------------------------------------
% PURPOSE:
%   Unpacks 3D connectivity matrices into individual subject files and
%   prepares them for NBS-Predict analysis. Includes automatic preprocessing
%   for structural connectomes using log-transformation.
%   
%   NEW FEATURE: Can extract a subnetwork based on specified ROI indices.
%
% USAGE:
%   Run this script from the project *root* (the folder that contains
%   data/, matrices/, and BrainRegions.csv).
%
% INPUTS:
%   - 3D connectivity in data/connectome/
%     Expected format: 164 × 164 × N_subjects (full connectome)
%   - Behavioral covariates CSV in data/behaviour/
%
% OUTPUTS:
%   - Individual subject matrices in matrices/subject_XXX.mat (log-transformed for structural)
%   - Individual raw matrices in matrices_raw/subject_XXX.mat (raw values before transformation)
%   - design.mat with behavioral/demographic variables
%   - BrainRegionsSubC.csv with all name regions (if roi_net = false)
%   - BrainRegions_roi_net.csv with filtered regions for roi analysis (if roi_net = true)
%
% NORMALIZATION PROCEDURES:
%   For structural connectomes, the script automatically applies log-transformation
%   to handle common issues:
%   
%   1. SKEWNESS: Structural connectivity often shows extreme right skew
%      due to many weak/absent connections and few strong ones
%   
%   2. OUTLIERS: Raw values can have extreme outliers (e.g., high fiber
%      counts in major tracts) that dominate analyses
%   
%
%   The log transformation (log(x + c)) compresses the right tail and:
%   - Reduces the influence of extreme outliers
%   - Brings distributions closer to normality
%   - Maintains the relative ordering of connections
%   - Preserves zero values (no connections)
%
%
% Author: [Massimo Lumaca]
% Date: [13/06/2025]
% Modified: [21/10/2025] - Changed to log-transformation
% Modified: [28/10/2025] - Replaced minmax scaling with raw values output
% -------------------------------------------------------------------------


% **EDIT THESE BEFORE RUNNING**
% colMain: Main outcome variable (e.g., clinical score, group label)
% colExtras: Additional covariates to include (e.g., age, sex)
colMain   = 'F3';      % Main variable of interest: F1, F5, PC1 (from F1 and F5)
colExtras = {'Age','Gender','eITV'};        % Additional covariates (e.g., {'Age', 'Gender'})

% =========================================================================
% ROI SUBNETWORK EXTRACTION SETTINGS
% =========================================================================
% Set roi_net = true to extract a subnetwork, false for full connectome
roi_net = false;  % EDIT THIS: Set to true to extract subnetwork

% Specify ROI indices to extract (1-based indexing)
% IMPORTANT: Update this array when roi_net = true!
% Example: auditory and motor regions
rois = [1, 12, 13, 14, 15, 16, 30, 52, 62, 63, 64, 65, 71, 87, 88, 98, 104, 136, 139, 145];

% =========================================================================
% MAIN SETTINGS
% =========================================================================
% Path to the source .mat file (relative to project root)
% EDIT THIS: Change filename to match your data
srcFile = fullfile('data', 'connectome', 'structural_connectome_subcortical_musicophilia_225.mat');

% Generate output filename based on original file
[~, orig_name, ~] = fileparts(srcFile);

% Path to behavioral/demographic data
covarCSV = fullfile('data','behaviour', ...
                    'behavioural_covariates.SC_225.csv');


% Automatically detect if this is structural connectivity
% (Structural data typically needs normalization; functional data usually doesn't)
isStructural = contains(srcFile, {'structural_connectome'});

% Destination directory for individual matrices (log-transformed for structural)
destDir = 'matrices';

% Destination directory for raw matrices (before any transformation)
destDirRaw = 'matrices_raw';

% Create the destination folder if it does not already exist
if ~exist(destDir, 'dir')
    mkdir(destDir);
end
% Clean up any existing .mat files to avoid mixing old and new data
oldFiles = fullfile(destDir, '*.mat');
if ~isempty(dir(oldFiles))
    fprintf('Removing existing *.mat files from "%s"...\n', destDir);
    delete(oldFiles);
end

% Create/cleanup destination folder for raw matrices
if ~exist(destDirRaw, 'dir')
    mkdir(destDirRaw);
end
oldRawFiles = fullfile(destDirRaw, '*.mat');
if ~isempty(dir(oldRawFiles))
    fprintf('Removing existing *.mat files from "%s"...\n', destDirRaw);
    delete(oldRawFiles);
end

% Load the 3-D connectome tensor
% Expected format: node × node × subject
S = load(srcFile);

% Retrieve the variable (assumes exactly ONE variable stored in the file)
fn = fieldnames(S);
assert(numel(fn) == 1, ...
    'Expected exactly one variable in %s; found %d.', srcFile, numel(fn));
FC = S.(fn{1});    % Expected size: node × node × N_subjects

% =========================================================================
% EXTRACT SUBNETWORK IF REQUESTED
% =========================================================================
if roi_net
    fprintf('Extracting subnetwork with %d ROIs...\n', length(rois));
    
    % Validate ROI indices
    if any(rois < 1)
        error('ROI indices must be positive integers (1-based indexing)');
    end
    
    if any(mod(rois, 1) ~= 0)
        error('ROI indices must be integers');
    end
    
    if length(unique(rois)) ~= length(rois)
        warning('Duplicate ROI indices detected. Removing duplicates...');
        rois = unique(rois);
    end
    
    max_roi = max(rois);
    if max_roi > size(FC, 1)
        error('ROI index %d exceeds matrix dimension %d', max_roi, size(FC, 1));
    end
    
    % Sort ROIs for consistent ordering
    rois = sort(rois);
    
    % Extract subnetwork for all subjects
    FC_sub = zeros(length(rois), length(rois), size(FC, 3));
    for ii = 1:size(FC, 3)
        % Extract rows and columns corresponding to selected ROIs
        FC_sub(:, :, ii) = FC(rois, rois, ii);
    end
    
    % Replace full connectome with subnetwork
    FC = FC_sub;
    
    fprintf('Subnetwork extracted: %d × %d × %d\n', size(FC, 1), size(FC, 2), size(FC, 3));
    
    % Update expected size for validation
    expected_size = length(rois);
    
    % Create filtered BrainRegions file
    fprintf('Creating filtered BrainRegions file for subnetwork...\n');
    brainRegionsFile = 'config/BrainRegionsSubC.csv';
    
    if exist(brainRegionsFile, 'file')
        try
            % Read the original file without headers
            brainData = readtable(brainRegionsFile, 'ReadVariableNames', false);
            
            % Add temporary index column (1-based)
            nRegions = size(brainData, 1);
            brainData = [table((1:nRegions)', 'VariableNames', {'Index'}), brainData];
            
            % Check if all ROI indices are valid
            if max(rois) > nRegions
                warning('Some ROI indices exceed the number of brain regions (%d). Invalid indices will be ignored.', nRegions);
                rois_valid = rois(rois <= nRegions);
            else
                rois_valid = rois;
            end
            
            % Filter to keep only selected ROIs
            brainData_filtered = brainData(rois_valid, :);
            
            % Remove the temporary index column before saving
            brainData_filtered(:, 1) = [];
            
            % Save filtered file
            outputFile = 'config/BrainRegions_roi_net.csv';
            writetable(brainData_filtered, outputFile, 'WriteVariableNames', false);
            
            fprintf('  Created %s with %d regions (from %d total)\n', ...
                outputFile, length(rois_valid), nRegions);
            
        catch ME
            warning('Could not process BrainRegions.csv: %s', ME.message);
            fprintf('  Continuing without creating filtered BrainRegions file.\n');
        end
    else
        fprintf('  BrainRegions.csv not found. Skipping creation of filtered file.\n');
    end
else
    % Using full connectome
    % Check if BrainRegionsSubC.csv exists to determine expected size
    if exist('config/BrainRegionsSubC.csv', 'file')
        try
            tempData = readtable('config/BrainRegionsSubC.csv', 'ReadVariableNames', false);
            expected_size = size(tempData, 1);  % Use actual number of regions
            fprintf('Expected matrix size: %d × %d (from config/BrainRegionsSubC.csv)\n', ...
                expected_size, expected_size);
        catch
            % If reading fails, use default size
            expected_size = 164;
            fprintf('Could not read config/BrainRegionsSubC.csv. Using default size: %d × %d\n', ...
                expected_size, expected_size);
        end
    else
        % Default to 164 for backward compatibility
        expected_size = 164;
        fprintf('config/BrainRegionsSubC.csv not found. Using default size: %d × %d\n', ...
            expected_size, expected_size);
    end
end

% =========================================================================
% DATA VALIDATION
% =========================================================================
fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('VALIDATING INPUT DATA\n');
fprintf('%s\n', repmat('=', 1, 70));

nSubj = size(FC, 3);
fprintf('Loaded connectome: %d × %d × %d (nodes × nodes × subjects)\n', ...
    size(FC, 1), size(FC, 2), nSubj);

% Basic validation
assert(size(FC, 1) == size(FC, 2), ...
    'Connectivity matrix must be square (nodes × nodes)');

% Check if size matches expected
if size(FC, 1) ~= expected_size
    warning(['Matrix size (%d × %d) does not match expected size (%d × %d). '...
             'This may indicate a mismatch with BrainRegions.csv or incorrect ROI selection.'], ...
        size(FC, 1), size(FC, 2), expected_size, expected_size);
end

% Check for NaN or Inf values
if any(isnan(FC(:)) | isinf(FC(:)))
    warning('Input data contains NaN or Inf values. These may cause issues.');
end

% =========================================================================
% STRUCTURAL CONNECTIVITY PREPROCESSING
% =========================================================================
if isStructural
    fprintf('\n%s\n', repmat('=', 1, 70));
    fprintf('PREPROCESSING STRUCTURAL CONNECTIVITY\n');
    fprintf('%s\n', repmat('=', 1, 70));
    
    % Store the original raw data for comparison and raw output
    FC_raw = FC;
    
    % Calculate statistics on raw data
    upper_tri_idx = triu(true(size(FC, 1)), 1);
    all_weights = [];
    for ii = 1:nSubj
        M = FC(:, :, ii);
        all_weights = [all_weights; M(upper_tri_idx)]; %#ok<AGROW>
    end
    
    % Remove exact zeros (absent connections) for statistics
    nonzero_weights = all_weights(all_weights > 0);
    
    fprintf('\nRaw connectivity statistics (excluding zeros):\n');
    fprintf('  Mean: %.2f\n', mean(nonzero_weights));
    fprintf('  Median: %.2f\n', median(nonzero_weights));
    fprintf('  Std: %.2f\n', std(nonzero_weights));
    fprintf('  Range: [%.2f, %.2f]\n', min(nonzero_weights), max(nonzero_weights));
    fprintf('  Percentage of zero connections: %.2f%%\n', ...
        100 * sum(all_weights == 0) / length(all_weights));
    
    % Compute skewness
    orig_skew = skewness(nonzero_weights);
    fprintf('  Skewness: %.3f\n', orig_skew);
    
    % ---------------------------------------------------------------------
    % LOG TRANSFORMATION
    % ---------------------------------------------------------------------
    fprintf('\nApplying log-transformation to reduce skewness...\n');
    
    % Determine offset (c) to handle small values
    % Use a small fraction of the minimum non-zero value
    min_nonzero = min(nonzero_weights);
    c = min_nonzero * 0.01;  % 1% of minimum non-zero value
    
    fprintf('  Using offset c = %.6f (1%% of min non-zero value)\n', c);
    fprintf('  Transformation: log(x + %.6f) for x > 0\n', c);
    
    % Apply transformation: log(x + c) for positive values, keep zeros as zero
    FC_transformed = zeros(size(FC));
    for ii = 1:nSubj
        M = FC(:, :, ii);
        M_trans = M;
        
        % Transform only non-zero values
        nonzero_mask = M > 0;
        M_trans(nonzero_mask) = log(M(nonzero_mask) + c);
        
        FC_transformed(:, :, ii) = M_trans;
    end
    
    % Calculate statistics on transformed data
    all_weights_trans = [];
    for ii = 1:nSubj
        M = FC_transformed(:, :, ii);
        all_weights_trans = [all_weights_trans; M(upper_tri_idx)]; %#ok<AGROW>
    end
    
    nonzero_weights_trans = all_weights_trans(all_weights_trans ~= 0);
    
    fprintf('\nTransformed connectivity statistics (excluding zeros):\n');
    fprintf('  Mean: %.2f\n', mean(nonzero_weights_trans));
    fprintf('  Median: %.2f\n', median(nonzero_weights_trans));
    fprintf('  Std: %.2f\n', std(nonzero_weights_trans));
    fprintf('  Range: [%.2f, %.2f]\n', min(nonzero_weights_trans), max(nonzero_weights_trans));
    
    trans_skew = skewness(nonzero_weights_trans);
    fprintf('  Skewness: %.3f\n', trans_skew);
    fprintf('  Skewness reduction: %.3f → %.3f (%.1f%% reduction)\n', ...
        orig_skew, trans_skew, 100 * (orig_skew - trans_skew) / orig_skew);
    
    % Use transformed data for further processing
    FC = FC_transformed;
else
    % For functional data, keep original (no transformation needed)
    FC_raw = FC;
    fprintf('\nFunctional connectivity detected - no transformation applied.\n');
end

% =========================================================================
% SAVE INDIVIDUAL SUBJECT MATRICES
% =========================================================================
fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('SAVING INDIVIDUAL SUBJECT MATRICES\n');
fprintf('%s\n', repmat('=', 1, 70));

fprintf('Saving %d subjects to:\n', nSubj);
fprintf('  - "%s" (processed/log-transformed)\n', destDir);
fprintf('  - "%s" (raw values)\n', destDirRaw);

for ii = 1:nSubj
    % Save processed matrix (log-transformed for structural, original for functional)
    M = FC(:, :, ii);
    M = (M + M') / 2;  % Ensure perfect symmetry
    fc = M; %#ok<NASGU>
    outFile = fullfile(destDir, sprintf('subject_%03d.mat', ii));
    save(outFile, 'fc');
    
    % Save raw matrix (before any transformation)
    M_raw = FC_raw(:, :, ii);
    M_raw = (M_raw + M_raw') / 2;  % Ensure perfect symmetry
    fc_raw = M_raw; %#ok<NASGU>
    outFileRaw = fullfile(destDirRaw, sprintf('subject_%03d.mat', ii));
    save(outFileRaw, 'fc_raw');
    
    if mod(ii, 50) == 0
        fprintf('  Saved %d/%d subjects\n', ii, nSubj);
    end
end

fprintf('All subjects saved to "%s" and "%s".\n', destDir, destDirRaw);

% =========================================================================
% COMPUTE AND SAVE GROUP AVERAGE CONNECTIVITY
% =========================================================================
fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('COMPUTING GROUP AVERAGE CONNECTIVITY\n');
fprintf('%s\n', repmat('=', 1, 70));

% Initialize average matrices
avg_fc = zeros(size(FC, 1), size(FC, 2));
avg_fc_raw = zeros(size(FC, 1), size(FC, 2));

% Load and accumulate all processed and raw subject matrices
for ii = 1:nSubj
    % Processed matrices
    subj_file = fullfile(destDir, sprintf('subject_%03d.mat', ii));
    subj_data = load(subj_file);
    avg_fc = avg_fc + subj_data.fc;
    
    % Raw matrices
    subj_file_raw = fullfile(destDirRaw, sprintf('subject_%03d.mat', ii));
    subj_data_raw = load(subj_file_raw);
    avg_fc_raw = avg_fc_raw + subj_data_raw.fc_raw;
end

% Compute averages
avg_fc = avg_fc / nSubj;
avg_fc_raw = avg_fc_raw / nSubj;

% Save processed average
if isStructural
    avg_filename = fullfile('data', 'connectome', [orig_name '_log_avg.mat']);
else
    avg_filename = fullfile('data', 'connectome', [orig_name '_avg.mat']);
end
save(avg_filename, 'avg_fc');
fprintf('Group average (processed) saved to: %s\n', avg_filename);

% Save raw average
if isStructural
    avg_raw_filename = fullfile('data', 'connectome', [orig_name '_raw_avg.mat']);
else
    avg_raw_filename = fullfile('data', 'connectome', [orig_name '_raw_avg.mat']);
end
save(avg_raw_filename, 'avg_fc_raw');
fprintf('Group average (raw) saved to: %s\n', avg_raw_filename);

fprintf('Average matrix size: %d × %d\n', size(avg_fc, 1), size(avg_fc, 2));

% =========================================================================
% DESIGN MATRIX CREATION
% =========================================================================
fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('CREATING DESIGN MATRIX\n');
fprintf('%s\n', repmat('=', 1, 70));

% Load behavioral data
T = readtable(covarCSV, 'PreserveVariableNames',true);
allCols = T.Properties.VariableNames;
 
% =========================================================================
% SPECIAL HANDLING FOR PC1 COMPUTATION
% =========================================================================
if strcmp(colMain, 'PC1')
    fprintf('Computing PC1 from F1 and F5...\n');
    
    % Check if F1 and F5 columns exist
    if ~all(ismember({'F1', 'F5'}, T.Properties.VariableNames))
        error('F1 and/or F5 columns not found in behavioral data for PC1 computation');
    end
    
    % Extract F1 and F5 data
    F1_data = T.F1;
    F5_data = T.F5;
    
    % Check for missing values
    valid_idx = ~(isnan(F1_data) | isnan(F5_data));
    if sum(~valid_idx) > 0
        warning('%d subjects have missing F1 or F5 data and will be excluded from PC1 computation', sum(~valid_idx));
    end
    
    % Standardize the data (mean=0, std=1) for PCA
    F1_std = (F1_data(valid_idx) - mean(F1_data(valid_idx))) / std(F1_data(valid_idx));
    F5_std = (F5_data(valid_idx) - mean(F5_data(valid_idx))) / std(F5_data(valid_idx));
    
    % Compute PCA
    data_matrix = [F1_std, F5_std];
    [coeff, score, ~, ~, explained] = pca(data_matrix);
    
    % Extract PC1 scores
    PC1_scores = nan(height(T), 1);  % Initialize with NaN for missing data
    PC1_scores(valid_idx) = score(:, 1);
    
    % Add PC1 to the table
    T.PC1 = PC1_scores;
    
    % Update allCols to include the new PC1 column
    allCols = T.Properties.VariableNames;
    
    % Report variance explained
    fprintf('  PC1 explains %.1f%% of variance in F1 and F5\n', explained(1));
    fprintf('  PC1 loadings: F1=%.3f, F5=%.3f\n', coeff(1,1), coeff(2,1));
end
 
% Validate that requested columns exist
if ~ismember(colMain, allCols)
    error('Column "%s" not found in %s.', colMain, covarCSV);
end
missingExtras = setdiff(colExtras, allCols);
if ~isempty(missingExtras)
    error('Extra column(s) not found: %s', strjoin(missingExtras,', '));
end

% Special handling for Gender variable if included
chosenCols = [colMain, colExtras];
if ismember('Gender', chosenCols)
    g = T{:,'Gender'};
    % Convert cell/string to numeric if needed
    if iscell(g) || isstring(g)
        tmp = str2double(string(g));
        if ~any(isnan(tmp))
            g = tmp;
        end
    end
    % Recode 1/2 to 0/1 for binary classification
    if isnumeric(g)
        g(g==2) = 0;
        T{:,'Gender'} = g;
        fprintf('  Recoded Gender: 2 → 0 (for binary classification)\n');
    else
        warning('Gender column not numeric—skipped recoding.');
    end
end

% Assemble the design matrix
firstCol = T{:,1};  % Subject IDs
if iscell(firstCol)
    firstCol = double(string(firstCol));
end

colsToGrab = [ {colMain}, colExtras ];
secondPlus = T{:, colsToGrab};

designMat = [firstCol, secondPlus];

% Verify that number of subjects matches
if size(designMat,1) ~= nSubj
    warning('design.mat has %d rows; %d subject matrices were created.', ...
            size(designMat,1), nSubj);
    fprintf('  Make sure subject order matches between data sources!\n');
end

% Save design matrix
save('design.mat','designMat');
fprintf('\ndesign.mat created (%d subjects × %d variables).\n', ...
    size(designMat,1), size(designMat,2));
fprintf('  Columns: SubjectID, %s\n', strjoin([{colMain}, colExtras], ', '));

fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('PREPROCESSING COMPLETE!\n');
fprintf('%s\n', repmat('=', 1, 70));

if roi_net
    fprintf('Subnetwork extracted with %d ROIs.\n', length(rois));
    fprintf('ROI indices used: %s\n', mat2str(rois));
    if exist('config/BrainRegions_roi_net.csv', 'file')
        fprintf('Filtered brain regions saved to config/BrainRegions_roi_net.csv\n');
    end
else
    fprintf('Full connectome processed.\n');
end

if isStructural
    fprintf('\nLog-transformation applied to structural connectivity.\n');
    fprintf('Transformation reduced skewness from %.3f to %.3f\n', orig_skew, trans_skew);
end

fprintf('\nOutput folders:\n');
fprintf('  - matrices/         : Processed matrices (log-transformed for structural)\n');
fprintf('  - matrices_raw/     : Raw matrices (original values before transformation)\n');

fprintf('\nReady for NBS-Predict analysis.\n');
fprintf('%s\n', repmat('=', 1, 70));