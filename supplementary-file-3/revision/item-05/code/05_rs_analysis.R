# ------------------------------------------------------------------------------
# Item #5 (Reviewer 2, comment 1 -- data leakage): relative success (RS) of genetic support on
# T-I pairs whose clinical outcome falls AFTER GPT-5's knowledge cutoff (1 Oct 2024) and that are
# not in the 13,022-pair historical cohort. RS uses Minikel et al.'s advancement_rr() verbatim
# (minikel_functions.R), exactly as in the manuscript.
#
# Run from repo root:
#   Rscript revision/item-05/code/05_rs_analysis.R [compiled_tsv] [outdir]
#
# Classifiers (supported = TRUE):
#   HUMAN  Minikel et al. human curation, recomputed from their pre-2023 association data
#          (03_human_support.py; reproduces pp_13k target_status 13,022/13,022)
#   ICES   GPT-5 + ICES rubric, manuscript prompt (code-zz/code/query_pooled.py) (verdict Strong / Very Strong)
#
# PRIMARY: phase-transition RS, cohort mirroring the 13k rule
#   (indication in Minikel indic.tsv with genetic_insight != none), phases as recorded by Citeline,
#   Phase I/II -> II, Phase II/III -> III, Pre-registration/Registered -> Launched.
# SENSITIVITY: all post-cutoff pairs; lower-phase mapping; Pre-registration as Phase III;
#   completed programmes only; by GPT-5 result source.
# STRICT LEAKAGE CHECK: pg-1 OOT candidates (outcome resolved after the cutoff: launched >= 2025
#   vs became inactive) -> P(launch | supported) / P(launch | unsupported), with and without the
#   pairs whose only post-cutoff events are administrative.
# ------------------------------------------------------------------------------
suppressPackageStartupMessages({
  library(data.table); library(dplyr); library(tidyr); library(binom); library(DescTools); library(glue)
})
args <- commandArgs(trailingOnly = TRUE)
comp_f <- if (length(args) >= 1) args[1] else "revision/item-05/results/compiled/post_cutoff_compiled.tsv"
outdir <- if (length(args) >= 2) args[2] else "revision/item-05/results/analysis"
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
source("revision/item-05/code/minikel_functions.R")

d0 <- fread(comp_f, data.table = FALSE, na.strings = c("", "NA"))
d0$ti_uid <- d0$uid
d0$ICES_score <- as.numeric(d0$ICES)
d0$HUMAN <- d0$human_supported %in% c(TRUE, "True", "TRUE")
d0$ICES  <- d0$verdict %in% c("Strong", "Very Strong")
d0$BOTH <- d0$HUMAN & d0$ICES; d0$ICES_ONLY <- d0$ICES & !d0$HUMAN; d0$HUMAN_ONLY <- d0$HUMAN & !d0$ICES
n_all <- nrow(d0)
n_res <- sum(!is.na(d0$verdict))
if (n_res < n_all) message(sprintf("NOTE: %d / %d pairs have a GPT-5 result; analyses use those only", n_res, n_all))

lg <- function(x) ifelse(is.na(x), NA, x %in% c(TRUE, "True", "TRUE"))
with_phase <- function(df, map) {
  for (s in c("succ_p_1", "succ_1_2", "succ_2_3", "succ_3_a")) df[[s]] <- lg(df[[paste0(s, "_", map)]])
  df[!is.na(df[[paste0("phase_", map)]]), ]
}
labels <- c(HUMAN = "Human curation (Minikel et al. 2024 data)", ICES = "GPT-5 + ICES rubric",
            BOTH = "Supported by both", ICES_ONLY = "Supported by ICES only", HUMAN_ONLY = "Supported by human only")

rs_run <- function(df, flag, analysis, subset) {
  df$target_status <- ifelse(df[[flag]], "genetically supported target", "unsupported target")
  df$genetic_insight <- "any"   # cohort filtering is done explicitly before calling
  advancement_rr(df) %>% as.data.frame() %>% filter(phase != "Preclinical") %>%
    transmute(analysis, method = labels[[flag]], subset, n_pairs = nrow(df), n_flagged = sum(df[[flag]]),
              transition = recode(as.character(phase), I = "Phase I -> II", II = "Phase II -> III",
                                  III = "Phase III -> Launched", `I-Launch` = "Phase I -> Launched"),
              supported_success = x_yes, supported_total = n_yes,
              unsupported_success = x_no, unsupported_total = n_no,
              p_success_supported = x_yes / n_yes, p_success_unsupported = x_no / n_no,
              RS = rs_mean, RS_l95 = rs_l, RS_u95 = rs_u)
}

dr <- d0[!is.na(d0$verdict), ]
cohort <- dr$genetic_insight != "none"
main_df <- with_phase(dr[cohort, ], "main")
sub_main <- sprintf("Post-cutoff, genetic-insight indications (%s pairs)", format(nrow(main_df), big.mark = ","))

res <- list()
for (f in c("HUMAN", "ICES")) res[[length(res) + 1]] <- rs_run(main_df, f, "PRIMARY: post-cutoff RS", sub_main)
for (f in c("BOTH", "ICES_ONLY", "HUMAN_ONLY")) res[[length(res) + 1]] <- rs_run(main_df, f, "Agreement strata (ICES vs human)", sub_main)

sens <- list(
  list("Sensitivity: all post-cutoff pairs (no genetic-insight filter)", with_phase(dr, "main")),
  list("Sensitivity: Phase I/II -> I, Phase II/III -> II", with_phase(dr[cohort, ], "low")),
  list("Sensitivity: Pre-registration counted as Phase III", with_phase(dr[cohort, ], "prereg3")),
  list("Sensitivity: completed programmes only (historical or launched)",
       with_phase(dr[cohort & (dr$`Current Development Status` == "historical" | dr$phase_main == "Launched"), ], "main")))
for (src in unique(na.omit(dr$gpt5_source)))
  sens[[length(sens) + 1]] <- list(paste0("Sensitivity: GPT-5 result source = ", src),
                                   with_phase(dr[cohort & dr$gpt5_source %in% src, ], "main"))
for (s in sens) for (f in c("HUMAN", "ICES"))
  res[[length(res) + 1]] <- rs_run(s[[2]], f, s[[1]], sprintf("%s pairs", format(nrow(s[[2]]), big.mark = ",")))
rs <- bind_rows(res)
fwrite(rs, file.path(outdir, "rs_post_cutoff.tsv"), sep = "\t")

# ---- P(G): share supported by highest phase reached (cf. manuscript Fig. 2A) ---------------------
pg <- main_df %>% mutate(stage = factor(phase_main, levels = c("I", "II", "III", "Launched"))) %>%
  group_by(stage) %>% summarize(n = n(), HUMAN = sum(HUMAN), ICES = sum(ICES), .groups = "drop") %>%
  bind_rows(main_df %>% summarize(stage = "All", n = n(), HUMAN = sum(HUMAN), ICES = sum(ICES))) %>%
  mutate(P_G_human = HUMAN / n, P_G_ices = ICES / n)
fwrite(pg, file.path(outdir, "pg_by_phase.tsv"), sep = "\t")

# ---- strict leakage check: OOT benchmark ---------------------------------------------------------
oot_run <- function(df, flag, subset) {
  y <- df$oot_label == 1; s <- df[[flag]]
  xs <- sum(y & s); ns <- sum(s); xu <- sum(y & !s); nu <- sum(!s)
  ci <- if (ns > 0 && nu > 0 && xu > 0) BinomRatioCI(xs, ns, xu, nu, conf = 0.95) else matrix(NA, 1, 3)
  ft <- fisher.test(matrix(c(xs, ns - xs, xu, nu - xu), 2))
  tibble(analysis = "STRICT: OOT benchmark (outcome resolved after cutoff)", method = labels[[flag]], subset,
         n_pairs = nrow(df), n_success = sum(y), n_flagged = ns,
         supported_success = xs, supported_total = ns, unsupported_success = xu, unsupported_total = nu,
         p_success_supported = xs / ns, p_success_unsupported = xu / nu,
         RS = ci[1], RS_l95 = ci[2], RS_u95 = ci[3],
         OR = unname(ft$estimate), OR_l95 = ft$conf.int[1], OR_u95 = ft$conf.int[2], fisher_p = ft$p.value)
}
oot <- dr[!is.na(dr$oot_label), ]
# OOT candidates are restricted to Minikel's 670 pp_13k indications, all of which have genetic insight
stopifnot(all(oot$genetic_insight != "none"))
adm <- lg(oot$oot_admin_only) %in% TRUE
oot_sets <- list(
  list(sprintf("OOT, genetic-insight indications (%d)", sum(oot$genetic_insight != "none")), oot[oot$genetic_insight != "none", ]),
  list(sprintf("OOT, genetic-insight, excl. administrative-only (%d)", sum(oot$genetic_insight != "none" & !adm)),
       oot[oot$genetic_insight != "none" & !adm, ]))
oo <- bind_rows(lapply(oot_sets, function(s) bind_rows(lapply(c("HUMAN", "ICES"), function(f) oot_run(s[[2]], f, s[[1]])))))
fwrite(oo, file.path(outdir, "oot_strict_check.tsv"), sep = "\t")

# ---- agreement + AUC of the continuous ICES score ------------------------------------------------
lv <- c("Insufficient", "Weak", "Moderate", "Strong", "Very Strong")
cm <- table(HUMAN = main_df$HUMAN, ICES_verdict = factor(main_df$verdict, lv))
fwrite(as.data.frame.matrix(cm) %>% tibble::rownames_to_column("HUMAN_supported"), file.path(outdir, "human_vs_ices.tsv"), sep = "\t")
bk <- CohenKappa(table(main_df$HUMAN, main_df$ICES), conf.level = 0.95)
auc <- function(score, y) { r <- rank(score); n1 <- sum(y); n0 <- sum(!y); (sum(r[y]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
il <- main_df %>% filter(!is.na(succ_1_2) | !is.na(succ_2_3) | !is.na(succ_3_a)) %>%
  filter(phase_main == "Launched" | `Current Development Status` == "historical")
oo_ins <- oot_sets[[1]][[2]]
agree <- tibble(metric = c("pairs in primary cohort", "human supported", "ICES supported", "both", "ICES only", "human only",
                           "binary agreement", "Cohen kappa (binary)",
                           "AUC of ICES score, launched vs ended (completed programmes)",
                           "AUC of ICES score, OOT launched vs inactive (genetic-insight)"),
                value = c(nrow(main_df), sum(main_df$HUMAN), sum(main_df$ICES), sum(main_df$BOTH), sum(main_df$ICES_ONLY),
                          sum(main_df$HUMAN_ONLY), mean(main_df$HUMAN == main_df$ICES), bk[1],
                          auc(il$ICES_score, il$phase_main == "Launched"),
                          auc(oo_ins$ICES_score, oo_ins$oot_label == 1)))
fwrite(agree, file.path(outdir, "agreement.tsv"), sep = "\t")

# ---- summary -------------------------------------------------------------------------------------
ref <- fread("Manuscript/Reviewer_response_cohort/Supplementary_Table_2x2_all_RS.tsv", data.table = FALSE) %>%
  filter(subset == "All 13,022 T-I pairs", analysis == "Genetic support vs. clinical success") %>%
  select(method, transition, RS, RS_l95, RS_u95) %>% distinct()
cell <- function(x) glue("{sprintf('%.2f', x$RS)} ({sprintf('%.2f', x$RS_l95)}-{sprintf('%.2f', x$RS_u95)})")
tab <- rs %>% filter(analysis %in% c("PRIMARY: post-cutoff RS", "Agreement strata (ICES vs human)")) %>%
  mutate(cell = glue("{cell(cur_data())} [{supported_success}/{supported_total} vs {unsupported_success}/{unsupported_total}]")) %>%
  select(analysis, method, transition, cell) %>% pivot_wider(names_from = transition, values_from = cell)
sink(file.path(outdir, "summary.txt"))
cat(sprintf("GPT-5 results available: %d / %d post-cutoff pairs\n\n", n_res, n_all))
cat("PRIMARY: RS (95% CI) [supported success/total vs unsupported success/total]\n", sub_main, "\n\n"); print(as.data.frame(tab), right = FALSE)
cat("\nReference: 13,022 historical pairs (manuscript)\n"); print(ref %>% mutate(cell = cell(cur_data())) %>% select(method, transition, cell) %>% as.data.frame(), right = FALSE)
cat("\nSensitivity analyses: Phase I -> Launched RS\n")
print(rs %>% filter(transition == "Phase I -> Launched") %>% mutate(RS = cell(cur_data())) %>%
        select(analysis, method, n_pairs, n_flagged, RS) %>% as.data.frame(), right = FALSE)
cat("\nP(G) by highest phase\n"); print(as.data.frame(pg))
cat("\nSTRICT OOT check\n"); print(as.data.frame(oo %>% select(subset, method, n_pairs, n_success, supported_success, supported_total,
                                                            unsupported_success, unsupported_total, RS, RS_l95, RS_u95, OR, fisher_p)))
cat("\nAgreement\n"); print(as.data.frame(agree))
sink()
cat(readLines(file.path(outdir, "summary.txt")), sep = "\n")
