# ============================================================
# Subcortical (between) connectivity): Mediation vs Moderation
# ------------------------------------------------------------
# Model 1 (Mediation):   F3 → SubC → MET  (with IQ, Age, Gender covariates)
# Model 1R (No-mediator): Remove MET ~ SubC for a true nested test (Δdf=1)
# Model 2 (Moderation):  MET ~ F3 + SubC + F3×SubC + IQ + Age + Gender
# ------------------------------------------------------------
# Key changes vs previous:
#  - F3 treated as EXOGENOUS (no regression on covariates)
#  - True nested mediation comparison (remove the b-path)
#  - Consistent preprocessing (z-score continuous; Gender as 0/1)
#  - Proper MI pooling with semTools::runMI (SEM) and mice::with/pool (lm)
#  - Report bootstrapped CIs for indirect when using FIML; pooled CIs otherwise
# ============================================================

suppressPackageStartupMessages({
  library(lavaan)
  library(semPlot)
  library(semTools)     # runMI, lavTestLRT.mi, parameter pooling
  library(psych)
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(corrplot)
  library(ggpubr)
  library(VIM)          # missing data visualization
  library(mice)         # multiple imputation
  library(interactions) # interact_plot (OLS moderation)
  library(lmtest)       # coeftest
  library(sandwich)     # vcovHC
})

# ------------------------
# 0) Paths & I/O
# ------------------------
setwd(".")
output_dir <- "results/mediation"
if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

# ------------------------
# 1) Load data
# ------------------------
dat <- read.csv("results/connectivity_features/connectivity_mediation_features.csv")

# ------------------------
# 2) Select & rename
# ------------------------
dat0 <- dat %>%
  select(Age, Gender, TotalMETScore, F3, IQ, subcortical_between_mean_conn) %>%
  rename(
    MET   = TotalMETScore,
    F3_S  = F3,   # lifetime training
    SubC = subcortical_between_mean_conn
  )

# ------------------------
# 3) Gender handling (binary 0/1)
# ------------------------
if (!is.numeric(dat0$Gender)) {
  if (is.factor(dat0$Gender) || is.character(dat0$Gender)) {
    lev <- unique(as.character(dat0$Gender))
    if (length(lev) == 2) {
      lev <- sort(lev)
      map <- setNames(c(0, 1), lev)
      dat0$Gender_num <- as.integer(map[as.character(dat0$Gender)])
      cat("Gender mapping (0/1):\n")
      print(map)
    } else {
      stop("Gender has more than 2 levels. Please recode to binary (0/1) before running.")
    }
  } else {
    stop("Gender is not numeric/factor/character. Please provide binary 0/1.")
  }
} else {
  # Assume already 0/1 (prints summary for sanity)
  dat0$Gender_num <- dat0$Gender
  cat("Gender is numeric. Summary:\n")
  print(summary(dat0$Gender_num))
}

# ------------------------
# 4) Missingness overview
# ------------------------
miss_tbl <- data.frame(
  Variable = c("Age", "Gender_num", "MET", "F3_S", "IQ", "SubC"),
  N_Missing = c(
    sum(is.na(dat0$Age)),
    sum(is.na(dat0$Gender_num)),
    sum(is.na(dat0$MET)),
    sum(is.na(dat0$F3_S)),
    sum(is.na(dat0$IQ)),
    sum(is.na(dat0$SubC))
  )
)
miss_tbl$Pct_Missing <- round(100 * miss_tbl$N_Missing / nrow(dat0), 1)
write.csv(miss_tbl, file.path(output_dir, "missingness_summary.csv"), row.names = FALSE)
print(miss_tbl)

pdf(file.path(output_dir, "missing_data_pattern_SubC.pdf"), width = 8, height = 6)
aggr(dat0[, c("Age","MET","F3_S","IQ","SubC")],
     col = c('navyblue','red'), numbers = TRUE, sortVars = TRUE,
     main = "Missing Data Pattern - SC-SM Analysis")
dev.off()

# Decision: impute if IQ missingness > 20%
iq_missing_pct <- mean(is.na(dat0$IQ))*100
use_imputation <- iq_missing_pct > 20
cat("IQ missing %:", round(iq_missing_pct,1), "| Using multiple imputation:", use_imputation, "\n")

# ------------------------
# 5) Scale continuous variables (z-scores). Do NOT scale Gender.
# ------------------------
scale01 <- function(x) as.numeric(scale(x))
datZ <- dat0 %>%
  mutate(
    Age_z  = scale01(Age),
    MET_z  = scale01(MET),
    F3_z   = scale01(F3_S),
    IQ_z   = scale01(IQ),
    SubC_z= scale01(SubC)
  )

# ------------------------
# 6) Descriptives & correlations
# ------------------------
desc <- psych::describe(datZ[, c("Age_z","MET_z","F3_z","IQ_z","SubC_z")])
write.csv(round(desc, 3), file.path(output_dir, "descriptives.csv"))
cor_mat <- cor(datZ[, c("MET","F3_S","IQ","Age","SubC")], use = "pairwise.complete.obs")
write.csv(round(cor_mat, 3), file.path(output_dir, "correlation_matrix.csv"))
pdf(file.path(output_dir, "correlation_matrix_SubC.pdf"), width = 7, height = 7)
corrplot(cor_mat, method = "color", type = "upper", order = "hclust",
         tl.col = "black", tl.srt = 45, addCoef.col = "black", number.cex = .7)
dev.off()

# ------------------------
# 7) Mediation models (F3 EXOGENOUS)
#     Full:   SubC_z ~ a*F3_z + covs ; MET_z ~ b*SubC_z + cprime*F3_z + covs
#     No-M:   SubC_z ~ a*F3_z + covs ; MET_z ~ ctot*F3_z + covs
#     Exogenous covariances among F3_z, IQ_z, Age_z, Gender_num
# ------------------------

# --- Model specifications ---
# CRITICAL: Constrain MET_z ~~ 0*SubC_z in BOTH models to prevent
# the reduced model from regaining the b-path via residual covariance

model_med_full <- '
  # mediator & outcome regressions
  SubC_z ~ a*F3_z + IQ_z + Age_z + Gender_num
  MET_z   ~ b*SubC_z + cprime*F3_z + IQ_z + Age_z + Gender_num

  # Constrain residual covariance to zero
  MET_z ~~ 0*SubC_z

  # effects
  indirect := a*b
  direct   := cprime
  total    := indirect + direct
'

model_med_nomedi <- '
  # mediator regression (same as full model)
  SubC_z ~ a*F3_z + IQ_z + Age_z + Gender_num
  
  # outcome regression WITHOUT b-path (SubC_z removed)
  MET_z   ~ ctot*F3_z + IQ_z + Age_z + Gender_num
  
  # CRITICAL: Constrain residual covariance to zero (same as full model)
  MET_z ~~ 0*SubC_z
'

# ------------------------
# 8) Fit mediation (FIML or MI pooled)
# ------------------------
set.seed(123)

if (!use_imputation) {
  # ---- FIML + bootstrap CIs for indirect
  fit_full <- sem(
    model_med_full, data = datZ,
    missing = "fiml",
    meanstructure = TRUE,
    fixed.x = TRUE,        # Treat exogenous vars as fixed
    auto.cov.y = FALSE,    # Don't auto-add endogenous covariances
    se = "bootstrap", bootstrap = 5000
  )
  fit_nom <- sem(
    model_med_nomedi, data = datZ,
    missing = "fiml",
    meanstructure = TRUE,
    fixed.x = TRUE,        # Treat exogenous vars as fixed
    auto.cov.y = FALSE,    # Don't auto-add endogenous covariances
    se = "bootstrap", bootstrap = 5000
  )
  
  # LRT (true nested: removes b-path => Δdf=1)
  med_LRT <- anova(fit_full, fit_nom)
  write.csv(as.data.frame(med_LRT), file.path(output_dir, "mediation_LRT.csv"), row.names = FALSE)
  
  # Parameter estimates with bootstrapped CIs
  pe_full <- parameterEstimates(fit_full, standardized = TRUE,
                                boot.ci.type = "bca.simple", ci = TRUE)
  write.csv(pe_full, file.path(output_dir, "mediation_param_estimates_full.csv"), row.names = FALSE)
  
} else {
  # ---- Multiple Imputation
  # Build a mids object for variables used in SEM
  imp_vars <- datZ %>% select(MET_z, F3_z, SubC_z, IQ_z, Age_z, Gender_num)
  # Basic imputation spec (predictors default); m=20 for stability
  imp <- mice(imp_vars, m = 20, maxit = 20, printFlag = FALSE, seed = 123)
  
  fit_full <- runMI(model_med_full, fun = "sem", data = imp, se = "standard",
                    estimator = "MLR", meanstructure = TRUE, 
                    fixed.x = TRUE, auto.cov.y = FALSE)
  fit_nom  <- runMI(model_med_nomedi, fun = "sem", data = imp, se = "standard",
                    estimator = "MLR", meanstructure = TRUE, 
                    fixed.x = TRUE, auto.cov.y = FALSE)
  
  # MI-pooled LRT (D3 method)
  med_LRT <- lavTestLRT.mi(fit_full, fit_nom)
  capture.output(med_LRT, file = file.path(output_dir, "mediation_LRT_MI.txt"))
  
  # MI-pooled parameter estimates (delta-method CIs)
  pe_full <- summary(fit_full, standardized = TRUE, ci = TRUE)
  capture.output(pe_full, file = file.path(output_dir, "mediation_param_estimates_full_MI.txt"))
  
  # NOTE: Bootstrapped CIs under MI require bootstrapLavaan.mi; omitted for brevity.
}

# ------------------------
# 9) Extract mediation effects
# ------------------------
get_effect <- function(pe, label) {
  if (is.data.frame(pe)) {
    row <- pe[pe$label == label, , drop = FALSE]
    if (nrow(row) == 0) return(c(NA, NA, NA, NA))
    return(c(row$est, row$ci.lower, row$ci.upper, row$pvalue))
  } else {
    # pe is a "summary" print under MI; re-extract via parameterEstimates if possible
    # For MI, grab parameterEstimates from the fitted object:
    pe_tab <- tryCatch(parameterEstimates(fit_full, standardized = TRUE, ci = TRUE),
                       error = function(e) NULL)
    if (is.null(pe_tab)) return(c(NA, NA, NA, NA))
    row <- pe_tab[pe_tab$label == label, , drop = FALSE]
    if (nrow(row) == 0) return(c(NA, NA, NA, NA))
    return(c(row$est, row$ci.lower, row$ci.upper, row$pvalue))
  }
}
indirect_vec <- get_effect(pe_full, "indirect")
direct_vec   <- get_effect(pe_full, "direct")
total_vec    <- get_effect(pe_full, "total")

# ------------------------
# 10) Moderation (OLS)
#     Compare base vs interaction to get ΔR² and test
#     If MI: pool coefficients and average ΔR² across imputations.
# ------------------------
form_base <- as.formula(MET_z ~ F3_z + IQ_z + SubC_z + Age_z + Gender_num)
form_int  <- as.formula(MET_z ~ F3_z + IQ_z + SubC_z + F3_z:SubC_z + Age_z + Gender_num)

if (!use_imputation) {
  mod_data <- datZ[, all.vars(form_int)]
  cc <- complete.cases(mod_data)
  mod_data <- mod_data[cc, ]
  
  fit_base <- lm(form_base, data = mod_data)
  fit_int  <- lm(form_int,  data = mod_data)
  
  # ΔR² and ANOVA
  R2_base <- summary(fit_base)$r.squared
  R2_int  <- summary(fit_int)$r.squared
  dR2     <- R2_int - R2_base
  anv     <- anova(fit_base, fit_int)
  
  # Robust SEs (HC3) for interaction term
  robust_coefs <- coeftest(fit_int, vcov. = vcovHC(fit_int, type = "HC3"))
  int_row <- robust_coefs[rownames(robust_coefs) == "F3_z:SubC_z", , drop = FALSE]
  
  write.csv(broom::tidy(fit_int), file.path(output_dir, "moderation_lm_tidy.csv"), row.names = FALSE)
  write.csv(as.data.frame(anv),    file.path(output_dir, "moderation_lm_anova_base_vs_int.csv"))
  robust_df <- data.frame(
    term      = rownames(robust_coefs),
    estimate  = robust_coefs[, "Estimate"],
    std.error = robust_coefs[, "Std. Error"],
    statistic = robust_coefs[, "t value"],
    p.value   = robust_coefs[, "Pr(>|t|)"],
    row.names = NULL,
    check.names = FALSE
  )
  write.csv(robust_df, file.path(output_dir, "moderation_lm_robustHC3.csv"), row.names = FALSE)
  
  
} else {
  # Moderation with MI pooling
  # Use the same mids (imp); fit base and interaction in each imputed dataset
  fit_base_mi <- with(data = imp, expr = lm(form_base))
  fit_int_mi  <- with(data = imp, expr = lm(form_int))
  pool_int    <- pool(fit_int_mi)
  
  # Extract pooled interaction coefficient
  summ_pool   <- summary(pool_int, conf.int = TRUE)
  int_pool    <- summ_pool[summ_pool$term == "F3_z:SubC_z", , drop = FALSE]
  
  # ΔR²: compute per-imputation and average
  R2_base_vec <- sapply(fit_base_mi$analyses, function(m) summary(m)$r.squared)
  R2_int_vec  <- sapply(fit_int_mi$analyses,  function(m) summary(m)$r.squared)
  dR2         <- mean(R2_int_vec - R2_base_vec, na.rm = TRUE)
  
  # Save
  write.csv(summ_pool, file.path(output_dir, "moderation_pooled_coefficients.csv"), row.names = FALSE)
  write.csv(data.frame(R2_base = R2_base_vec, R2_int = R2_int_vec,
                       dR2 = R2_int_vec - R2_base_vec),
            file.path(output_dir, "moderation_R2_by_imputation.csv"), row.names = FALSE)
}

# ------------------------
# 10.5) Conditional effects (simple slopes) of F3 at SC–SM = -1, 0, +1 SD
# ------------------------

simple_slopes_out <- file.path(output_dir, "moderation_simple_slopes.csv")

if (!use_imputation) {
  # --- Single-model case (use robust HC3 variance) ---
  stopifnot(exists("fit_int"), inherits(fit_int, "lm"))
  
  b <- coef(fit_int)
  V <- sandwich::vcovHC(fit_int, type = "HC3")  # robust variance-covariance
  
  # Helper: slope of F3 at SC level z, its SE using delta method, t, p
  slope_at <- function(z) {
    # beta_F3(z) = b_F3 + z * b_F3xSC
    beta <- unname(b["F3_z"] + z * b["F3_z:SubC_z"])
    var  <- V["F3_z","F3_z"] +
      (z^2)*V["F3_z:SubC_z","F3_z:SubC_z"] +
      2*z*V["F3_z","F3_z:SubC_z"]
    se   <- sqrt(var)
    tval <- beta / se
    df   <- fit_int$df.residual
    pval <- 2*pt(abs(tval) * -1, df = df)  # two-sided
    c(beta = beta, SE = se, t = tval, p = pval)
  }
  
  levels <- c(-1, 0, 1)
  labs   <- c("Low SC–SM (−1 SD)", "Mean SC–SM (0)", "High SC–SM (+1 SD)")
  M <- t(vapply(levels, slope_at, numeric(4L)))
  simple_df <- data.frame(
    Level = labs,
    `β (std.)` = round(M[, "beta"], 3),
    SE         = round(M[, "SE"],   3),
    t          = round(M[, "t"],    2),
    `p-value`  = signif(M[, "p"],   3),
    check.names = FALSE
  )
  write.csv(simple_df, simple_slopes_out, row.names = FALSE)
  print(simple_df)
  
} else {
  # --- MI case: compute per-imputation slopes then pool with Rubin's rules ---
  stopifnot(exists("fit_int_mi"))
  
  # Extract per-imputation coefficients and (model-based) vcov
  analyses <- fit_int_mi$analyses
  m <- length(analyses)
  if (m < 2) stop("Not enough imputations to pool simple slopes.")
  
  # Compute per-imputation Q (slope) and U (its variance) at each z
  levels <- c(-1, 0, 1)
  labs   <- c("Low SC–SM (−1 SD)", "Mean SC–SM (0)", "High SC–SM (+1 SD)")
  
  pool_one_level <- function(z) {
    Q <- numeric(m)   # estimates
    U <- numeric(m)   # variances
    
    for (i in seq_len(m)) {
      bi <- coef(analyses[[i]])
      Vi <- vcov(analyses[[i]])  # model-based vcov; robust + MI is non-trivial
      
      beta <- unname(bi["F3_z"] + z * bi["F3_z:SubC_z"])
      var  <- Vi["F3_z","F3_z"] +
        (z^2)*Vi["F3_z:SubC_z","F3_z:SubC_z"] +
        2*z*Vi["F3_z","F3_z:SubC_z"]
      
      Q[i] <- beta
      U[i] <- var
    }
    
    # Rubin's rules
    Qbar <- mean(Q)
    Ubar <- mean(U)
    B    <- var(Q)  # between-imputation variance
    Tvar <- Ubar + (1 + 1/m) * B
    SE   <- sqrt(Tvar)
    
    # df (Barnard & Rubin)
    lam <- (1 + 1/m) * B / Tvar
    df_old <- (m - 1) / (lam^2)
    # approximate df for Ubar (complete-data) – use average residual df
    df_complete <- mean(vapply(analyses, function(mod) mod$df.residual, numeric(1)))
    df <- 1 / ( (1/df_old) + (1/df_complete) )
    
    tval <- Qbar / SE
    pval <- 2 * pt(abs(tval) * -1, df = df)
    
    c(beta = Qbar, SE = SE, t = tval, p = pval)
  }
  
  M <- t(vapply(levels, pool_one_level, numeric(4L)))
  simple_df <- data.frame(
    Level = labs,
    `β (std.)` = round(M[, "beta"], 3),
    SE         = round(M[, "SE"],   3),
    t          = round(M[, "t"],    2),
    `p-value`  = signif(M[, "p"],   3),
    check.names = FALSE
  )
  write.csv(simple_df, simple_slopes_out, row.names = FALSE)
  print(simple_df)
}

# Also write a short summary row with R²_base, R²_int, and ΔR² (if available)
r2_summary_path <- file.path(output_dir, "moderation_model_comparison.csv")
if (exists("R2_base") && exists("R2_int")) {
  write.csv(
    data.frame(
      R2_main_effects = round(R2_base, 3),
      R2_with_interaction = round(R2_int, 3),
      delta_R2 = round(R2_int - R2_base, 3)
    ),
    r2_summary_path,
    row.names = FALSE
  )
} else if (exists("R2_base_vec") && exists("R2_int_vec")) {
  write.csv(
    data.frame(
      R2_main_effects_mean = round(mean(R2_base_vec), 3),
      R2_with_interaction_mean = round(mean(R2_int_vec), 3),
      delta_R2_mean = round(mean(R2_int_vec - R2_base_vec), 3)
    ),
    r2_summary_path,
    row.names = FALSE
  )
}

# ------------------------
# 11) Visuals
# ------------------------
# Mediation path diagram
pdf(file.path(output_dir, "sem_paths_mediation_full.pdf"), width = 10, height = 7)
semPaths(fit_full, what = "std", layout = "tree2",
         edge.label.cex = .7, sizeMan = 7, sizeLat = 9,
         residuals = FALSE, nCharNodes = 0,
         title = TRUE, title.cex = 1.1)
dev.off()

# ---- Mediation effects plot: ALWAYS create a page ----
# ---- Mediation effects plot: ALWAYS create a page ----
pdf(file.path(output_dir, "mediation_effects_CI.pdf"), width = 8, height = 5)

pe_ok <- (exists("pe_full") &&
            is.data.frame(pe_full) &&
            any(pe_full$label %in% c("indirect","direct","total")))

if (pe_ok) {
  eff_tab <- subset(pe_full, label %in% c("indirect","direct","total"),
                    select = c(label, est, ci.lower, ci.upper))
  # coerce to numeric
  eff_tab$est      <- as.numeric(eff_tab$est)
  eff_tab$ci.lower <- as.numeric(eff_tab$ci.lower)
  eff_tab$ci.upper <- as.numeric(eff_tab$ci.upper)
  
  # ORDER: Direct, Indirect, Total
  eff_tab$label <- factor(eff_tab$label,
                          levels = c("direct","indirect","total"),
                          labels = c("Direct (c′)", "Indirect (a×b)", "Total"))
  
  g <- ggplot(eff_tab, aes(x = label, y = est, fill = label)) +
    geom_col() +
    geom_errorbar(aes(ymin = ci.lower, ymax = ci.upper), width = .2) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    scale_fill_manual(values = c(
      "Direct (c′)"      = "#d9d9d9",  # light gray
      "Indirect (a×b)"   = "#f2f2f2",  # lightest gray
      "Total"            = "#7a7a7a"   # darker gray
    ), guide = "none") +
    theme_minimal() +
    labs(title = "Mediation effects with 95% CI",
         x = NULL, y = "Standardized effect (β)")
  print(g)
} else {
  plot.new()
  text(.5, .6, "Mediation effects not available", cex = 1.2)
  text(.5, .45, "Expected labels in pe_full: indirect, direct, total.", cex = .9)
}
dev.off()

# ---- Moderation interaction plot: ALWAYS create a page ----
# ---- Moderation interaction plot: ALWAYS create a page ----
pdf(file.path(output_dir, "moderation_interaction_plot.pdf"), width = 8, height = 6)

if (!use_imputation && exists("fit_int") && inherits(fit_int, "lm")) {
  # ensure mod_data exists
  if (!exists("mod_data")) {
    mod_data <- tryCatch(model.frame(fit_int), error = function(e) NULL)
  }
  
  if (!is.null(mod_data)) {
    at_sc <- c(-1, 0, 1)
    x_min <- min(mod_data$F3_z, na.rm = TRUE)
    x_max <- max(mod_data$F3_z, na.rm = TRUE)
    
    # prediction grid for lines
    grid <- expand.grid(
      F3_z       = seq(x_min, x_max, length.out = 120),
      SubC_z    = at_sc,
      IQ_z       = 0,
      Age_z      = 0,
      Gender_num = 0
    )
    grid$MET_hat <- predict(fit_int, newdata = grid)
    grid$SC_lab  <- factor(grid$SubC_z, levels = at_sc,
                           labels = c("SC–SM: -1 SD", "SC–SM: 0", "SC–SM: +1 SD"))
    
    # group points to match the 3 SC–SM reference levels
    mod_data$SC_lab <- cut(mod_data$SubC_z,
                           breaks = c(-Inf, -1, 1, Inf),
                           labels = c("SC–SM: -1 SD", "SC–SM: 0", "SC–SM: +1 SD"),
                           right = TRUE)
    
    g2 <- ggplot() +
      # observed points
      geom_point(data = mod_data, aes(x = F3_z, y = MET_z, shape = SC_lab),
                 alpha = 0.35, size = 1, na.rm = TRUE) +
      # predicted lines
      geom_line(data = grid, aes(x = F3_z, y = MET_hat, linetype = SC_lab)) +
      theme_minimal() +
      labs(title = "Moderation: Simple slopes of F3 at SC–SM levels",
           x = "F3 (z)", y = "MET (z)",
           linetype = NULL, shape = NULL)
    print(g2)
  } else {
    plot.new()
    text(.5, .6, "Interaction model not available for plotting", cex = 1.2)
    text(.5, .45, "Could not reconstruct model.frame(fit_int).", cex = .9)
  }
} else {
  plot.new()
  text(.5, .6, "Interaction model not available for plotting", cex = 1.2)
  text(.5, .45, "Check fit_int exists and use_imputation == FALSE.", cex = .9)
}
dev.off()



# ------------------------
# 12) Summaries & comparison table
# ------------------------
# LRT p-value
if (!use_imputation) {
  LRT_p <- as.numeric(med_LRT$`Pr(>Chisq)`[2])
} else {
  # lavTestLRT.mi prints an object; extract p-value if available, else NA
  LRT_p <- tryCatch({
    as.numeric(med_LRT["Pr(>Chisq)"][2, 1])
  }, error = function(e) NA)
}

# Moderation stats
if (!use_imputation) {
  int_beta  <- as.numeric(coef(fit_int)["F3_z:SubC_z"])
  int_p     <- summary(fit_int)$coefficients["F3_z:SubC_z", "Pr(>|t|)"]
  # robust p (optional):
  int_p_HC3 <- tryCatch({
    as.numeric(coeftest(fit_int, vcov. = vcovHC(fit_int, type="HC3"))["F3_z:SubC_z","Pr(>|t|)"])
  }, error = function(e) NA)
  R2b <- R2_base; R2i <- R2_int
} else {
  int_beta  <- if (nrow(int_pool) == 0) NA else int_pool$estimate
  int_p     <- if (nrow(int_pool) == 0) NA else int_pool$p.value
  int_p_HC3 <- NA
  R2b <- mean(R2_base_vec); R2i <- mean(R2_int_vec)
}

comp <- data.frame(
  Model = c("Mediation (full vs no-mediator)", "Moderation (interaction)"),
  Key_Test = c("LRT for b-path (Δdf=1)", "β(F3×SubC) & ΔR²"),
  Estimate_or_Δ = c(
    paste0("Indirect (a*b) = ", round(indirect_vec[1], 3),
           " [", round(indirect_vec[2], 3), ", ", round(indirect_vec[3], 3), "]"),
    paste0("β = ", round(int_beta, 3), 
           ", ΔR² = ", round(R2i - R2b, 3))
  ),
  p_value = c(ifelse(is.na(LRT_p), "NA", formatC(LRT_p, format="f", digits=3)),
              ifelse(is.na(int_p), "NA", formatC(int_p, format="f", digits=3)))
)
write.csv(comp, file.path(output_dir, "comparison_table.csv"), row.names = FALSE)
print(comp)

# ------------------------
# 13) Text report
# ------------------------
sink(file.path(output_dir, "report_SubC_reimpl.txt"))
cat("SC–SM: Mediation vs Moderation (Re-implementation)\n")
cat("===============================================\n\n")
cat("F3 treated as EXOGENOUS. Covariates (IQ, Age, Gender) enter SubC and MET.\n")
cat("Mediation comparison is TRUE NESTED (remove MET ~ SubC; Δdf=1).\n\n")

cat("Missingness summary (%, N=", nrow(dat0), "):\n", sep = "")
print(miss_tbl); cat("\n")
cat("IQ missing %:", round(iq_missing_pct,1), " | Multiple Imputation:", use_imputation, "\n\n")

cat("Mediation LRT p-value (full vs no-mediator): ", ifelse(is.na(LRT_p), "NA", LRT_p), "\n")
cat("Indirect (a*b): est=", round(indirect_vec[1],3),
    " CI=[", round(indirect_vec[2],3), ", ", round(indirect_vec[3],3), "]",
    " p=", round(indirect_vec[4],3), "\n\n")

cat("Moderation:\n")
cat("  β(F3×SubC) =", round(int_beta,3), 
    " | p =", ifelse(is.na(int_p), "NA", round(int_p,3)),
    " | ΔR² =", round(R2i - R2b, 3), "\n")
if (!is.na(int_p_HC3)) cat("  (Robust HC3 p ≈", round(int_p_HC3,3), ")\n")
cat("\nNotes:\n")
cat("- Global SEM fit indices are not relied upon because the models are near-saturated.\n")
cat("- Inference for mediation comes from indirect effect CI and nested LRT (Δdf=1).\n")
cat("- Inference for moderation comes from the interaction term and ΔR².\n")
cat("- MI pooling uses semTools::runMI for SEM and mice::with/pool for OLS.\n")
sink()

cat("\n=== DONE ===\nOutput in: ", normalizePath(output_dir), "\n", sep = "")


