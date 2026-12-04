# ------------------------------------------------------------------------------
# Item #6: does the simple one-sentence prompt carry the same clinical signal as
# the ICES rubric?  Relative success (RS) across phase transitions, computed
# with Minikel et al.'s advancement_rr() (verbatim, minikel_functions.R) exactly
# as in the manuscript / Manuscript/Reviewer_response_cohort/make_2x2_tables.R.
#
# Run from repo root:
#   Rscript revision/item-06/code/06_rs_analysis.R [simple_tsv] [outdir]
# defaults: revision/item-06/results/full_13k/simple-prompt-13k.tsv, revision/item-06/results/full_13k/analysis
#
# Classifiers compared (supported = TRUE):
#   HUMAN   Minikel et al. human curation (target_status)
#   ICES    GPT-5 + ICES rubric, Streaming API (manuscript main; verdict Strong/Very Strong)
#   SIMPLE  GPT-5 + one-sentence prompt, Batch API (answer Strong/Very Strong)
# plus SIMPLE level thresholds, SIMPLE x ICES agreement strata, SIMPLE x HUMAN
# agreement strata, and a completed-programmes-only sensitivity analysis.
# ------------------------------------------------------------------------------
suppressPackageStartupMessages({
  library(data.table); library(dplyr); library(tidyr); library(binom); library(DescTools); library(glue)
})
args <- commandArgs(trailingOnly = TRUE)
simple_f <- if (length(args) >= 1) args[1] else "revision/item-06/results/full_13k/simple-prompt-13k.tsv"
outdir   <- if (length(args) >= 2) args[2] else "revision/item-06/results/full_13k/analysis"
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
source("revision/item-06/code/minikel_functions.R")

base   <- fread("data/pp_13k.tsv", data.table = FALSE)
pooled <- fread("result-compiled/openai-pooled.tsv", data.table = FALSE); names(pooled)[1] <- "uid"
simple <- fread(simple_f, data.table = FALSE) %>% select(uid, simple_answer)
d <- base %>% left_join(pooled %>% select(uid, verdict, ICES), by = "uid") %>% left_join(simple, by = "uid")
stopifnot(nrow(d) == 13022, !any(is.na(d$verdict)))
n_missing <- sum(is.na(d$simple_answer) | d$simple_answer == "")
if (n_missing > 0) warning(n_missing, " pairs lack a simple-prompt answer; treated as unsupported")

lv  <- c("Insufficient", "Weak", "Moderate", "Strong", "Very Strong")
sup <- c("Strong", "Very Strong")
d <- d %>% mutate(
  HUMAN = target_status == "genetically supported target",
  ICES  = verdict %in% sup,
  SIMPLE = simple_answer %in% sup,
  SIMPLE_geModerate = simple_answer %in% c("Moderate", sup),
  SIMPLE_VeryStrong = simple_answer == "Very Strong",
  BOTH_SI = SIMPLE & ICES, ICES_ONLY = ICES & !SIMPLE, SIMPLE_ONLY = SIMPLE & !ICES,
  BOTH_SH = SIMPLE & HUMAN, HUMAN_ONLY_vS = HUMAN & !SIMPLE, SIMPLE_ONLY_vH = SIMPLE & !HUMAN,
  status = ifelse(!is.na(hcat), "completed/discontinued", "still active"))

rs_run <- function(df, flag, analysis, method, subset = "All 13,022 T-I pairs") {
  df$target_status <- ifelse(df[[flag]], "genetically supported target", "unsupported target")
  advancement_rr(df) %>% as.data.frame() %>% filter(phase != "Preclinical") %>%
    transmute(analysis, method, subset, n_flagged = sum(df[[flag]]),
              transition = recode(as.character(phase), I = "Phase I -> II", II = "Phase II -> III",
                                  III = "Phase III -> Launched", `I-Launch` = "Phase I -> Launched"),
              supported_success = x_yes, supported_total = n_yes,
              unsupported_success = x_no, unsupported_total = n_no,
              p_success_supported = x_yes / n_yes, p_success_unsupported = x_no / n_no,
              RS = rs_mean, RS_l95 = rs_l, RS_u95 = rs_u)
}

res <- list(
  rs_run(d, "HUMAN",  "Main comparison", "Human curation (Minikel et al. 2024)"),
  rs_run(d, "ICES",   "Main comparison", "GPT-5 + ICES rubric (manuscript)"),
  rs_run(d, "SIMPLE", "Main comparison", "GPT-5 + simple one-sentence prompt"),
  rs_run(d, "SIMPLE_geModerate", "Simple-prompt threshold", "Simple prompt: Moderate or stronger"),
  rs_run(d, "SIMPLE_VeryStrong", "Simple-prompt threshold", "Simple prompt: Very Strong only"),
  rs_run(d, "BOTH_SI",     "Agreement strata (simple vs ICES)", "Supported by both"),
  rs_run(d, "ICES_ONLY",   "Agreement strata (simple vs ICES)", "Supported by ICES only"),
  rs_run(d, "SIMPLE_ONLY", "Agreement strata (simple vs ICES)", "Supported by simple prompt only"),
  rs_run(d, "BOTH_SH",        "Agreement strata (simple vs human)", "Supported by both"),
  rs_run(d, "HUMAN_ONLY_vS",  "Agreement strata (simple vs human)", "Supported by human curation only"),
  rs_run(d, "SIMPLE_ONLY_vH", "Agreement strata (simple vs human)", "Supported by simple prompt only"))
dc <- d[d$status == "completed/discontinued", ]
for (f in c("HUMAN", "ICES", "SIMPLE"))
  res[[length(res) + 1]] <- rs_run(dc, f, "Sensitivity: completed programmes only",
                                   c(HUMAN = "Human curation (Minikel et al. 2024)", ICES = "GPT-5 + ICES rubric (manuscript)",
                                     SIMPLE = "GPT-5 + simple one-sentence prompt")[[f]],
                                   "8,906 pairs with a final outcome")
rs <- bind_rows(res)
fwrite(rs, file.path(outdir, "rs_all.tsv"), sep = "\t")

# ---- agreement ---------------------------------------------------------------
ds <- d %>% filter(simple_answer %in% lv)
cm <- table(ICES_verdict = factor(ds$verdict, lv), simple_answer = factor(ds$simple_answer, lv))
fwrite(as.data.frame.matrix(cm) %>% tibble::rownames_to_column("ICES_verdict"), file.path(outdir, "confusion_ICES_vs_simple.tsv"), sep = "\t")
kap  <- CohenKappa(cm, conf.level = 0.95)
wkap <- CohenKappa(cm, weights = "Equal-Spacing", conf.level = 0.95)
bk   <- CohenKappa(table(ds$ICES, ds$SIMPLE), conf.level = 0.95)
hk   <- CohenKappa(table(ds$HUMAN, ds$SIMPLE), conf.level = 0.95)
agree <- tibble(
  metric = c("n pairs with simple answer", "supported: human", "supported: ICES", "supported: simple",
             "exact 5-level agreement (simple vs ICES)", "Cohen kappa 5-level", "weighted kappa 5-level (linear)",
             "binary agreement (simple vs ICES)", "Cohen kappa binary (simple vs ICES)",
             "simple-only supported", "ICES-only supported", "both supported",
             "binary agreement (simple vs human)", "Cohen kappa binary (simple vs human)",
             "Spearman rho (ordinal levels)"),
  value = c(nrow(ds), sum(ds$HUMAN), sum(ds$ICES), sum(ds$SIMPLE),
            mean(ds$verdict == ds$simple_answer), kap[1], wkap[1],
            mean(ds$ICES == ds$SIMPLE), bk[1],
            sum(ds$SIMPLE & !ds$ICES), sum(ds$ICES & !ds$SIMPLE), sum(ds$ICES & ds$SIMPLE),
            mean(ds$HUMAN == ds$SIMPLE), hk[1],
            cor(match(ds$verdict, lv), match(ds$simple_answer, lv), method = "spearman")),
  l95 = c(rep(NA, 5), kap[2], wkap[2], NA, bk[2], NA, NA, NA, NA, hk[2], NA),
  u95 = c(rep(NA, 5), kap[3], wkap[3], NA, bk[3], NA, NA, NA, NA, hk[3], NA))
fwrite(agree, file.path(outdir, "agreement.tsv"), sep = "\t")

# ---- console / markdown summary -----------------------------------------------
fmt <- function(x) sprintf("%.2f (%.2f-%.2f)", x$RS, x$RS_l95, x$RS_u95)
main <- rs %>% filter(analysis == "Main comparison") %>%
  mutate(cell = glue("{sprintf('%.2f', RS)} ({sprintf('%.2f', RS_l95)}-{sprintf('%.2f', RS_u95)}) [{supported_total}]")) %>%
  select(method, transition, cell) %>% pivot_wider(names_from = transition, values_from = cell)
sink(file.path(outdir, "summary.txt"))
cat("Relative success, RS (95% CI) [n supported in transition]\n\n"); print(as.data.frame(main), right = FALSE)
cat("\nAgreement\n"); print(as.data.frame(agree))
cat("\nConfusion (rows = ICES verdict, cols = simple answer)\n"); print(cm)
sink()
cat(readLines(file.path(outdir, "summary.txt")), sep = "\n")
