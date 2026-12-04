# Item #7, step 5 (free, offline): outcomes and verification by setdiff category (04_setdiff.py).
#   13k:         Phase I -> Launched RS vs pairs supported by neither method (Minikel advancement_rr, unchanged),
#                plus the concluded-programme OR (launched vs ended).
#   post-cutoff: the 1,711-pair strict set; launch rate vs pairs supported by neither (RR, Katz CI; Fisher p).
#   tiers:       coverage and RS of GPT-5 support after removing categories (13k: vs all other pairs).
# Run from the repo root:  Rscript revision/item-07/code/05_setdiff.R
suppressMessages({library(data.table); library(dplyr); library(tidyr); library(binom); library(DescTools); library(glue)})
source("revision/item-05/code/minikel_functions.R")
out <- "revision/item-07/results"
lg <- function(x) ifelse(is.na(x), NA, x %in% c(TRUE, "True", "TRUE", 1, "1", "1.0"))
fmt <- function(m, l, u, dg = 2) ifelse(is.na(m), "", glue("{formatC(m, dg, format='f')} ({formatC(l, dg, format='f')}-{formatC(u, dg, format='f')})"))
pct <- function(x) round(100 * mean(x, na.rm = TRUE))

# ---------------- 13k ----------------
d <- fread(file.path(out, "setdiff_pairs_13k.tsv"), data.table = FALSE, na.strings = c("", "NA"))
for (s in c("succ_p_1", "succ_1_2", "succ_2_3", "succ_3_a", "launched", "oncology", "drug_kw_reasoning", "ot_germline",
            "ot_somatic", "A_strict", "agent_hgc_supported", "agent_hgc_contradicted_only")) d[[s]] <- lg(d[[s]])
d$genetic_insight <- "any"; d$ti_uid <- d$uid

rs_vs <- function(df, flag, ref) {
  s <- df[flag | ref, ]; f <- flag[flag | ref]
  s$target_status <- ifelse(f, "genetically supported target", "unsupported target")
  r <- advancement_rr(s) %>% as.data.frame() %>% filter(phase == "I-Launch")
  cc <- s$outcome != "active"; y <- s$outcome[cc] == "launched"; ff <- f[cc]
  ft <- fisher.test(matrix(c(sum(y & ff), sum(ff) - sum(y & ff), sum(y & !ff), sum(!ff) - sum(y & !ff)), 2))
  tibble(n = sum(f), launched = sum(s$launched[f]), RS_I_Launch = fmt(r$rs_mean, r$rs_l, r$rs_u),
         OR_concluded = fmt(unname(ft$estimate), ft$conf.int[1], ft$conf.int[2]), rs = r$rs_mean)
}
describe <- function(x) tibble(
  oncology_pct = pct(x$oncology), HGC_mean = round(mean(x$HGC), 1),
  OT_confirmed_pct = pct(ifelse(x$cat_key %in% "A" | x$group %in% "x", x$ot_somatic, x$ot_germline)),
  agent_A_strict_pct = pct(x$A_strict), agent_hgc_supported_pct = pct(x$agent_hgc_supported),
  agent_hgc_contradicted_only_pct = pct(x$agent_hgc_contradicted_only),
  drug_kw_pct = if (all(x$group == "HUMAN_ONLY")) NA else pct(x$drug_kw_reasoning))  # keyword flag computed for GPT-supported pairs only

nei <- d$group == "NEITHER"
rows <- list()
for (k in c("A", "B", "C", "D", "E")) {
  f <- d$group == "GPT_ONLY" & d$cat_key %in% k
  rows[[k]] <- bind_cols(tibble(stratum = unique(d$category[f])), rs_vs(d, f, nei), describe(d[f, ]))
}
for (g in c("GPT_ONLY", "BOTH", "HUMAN_ONLY")) {
  f <- d$group == g
  x <- d[f, ]; x$cat_key <- NA
  rows[[g]] <- bind_cols(tibble(stratum = paste0("[ref] ", g)), rs_vs(d, f, nei), describe(x))
}
t13 <- bind_rows(rows) %>% select(-rs)
# somatic pairs: share with an independent somatic record at the indication
som <- d$group == "GPT_ONLY" & d$cat_key %in% "A"
som_conf <- lg(d$somatic_confirmed[som])

# tiers: GPT-5 support with categories removed, vs every other pair (as in the manuscript's Fig. 2)
gpt <- d$group %in% c("BOTH", "GPT_ONLY")
tier <- function(lab, f) { r <- rs_vs(d, f, !f); tibble(tier = lab, n = r$n, launched = r$launched, RS_I_Launch = r$RS_I_Launch, OR_concluded = r$OR_concluded) }
tiers <- bind_rows(
  tier("Human curation (Minikel et al.)", d$group %in% c("BOTH", "HUMAN_ONLY")),
  tier("GPT-5 as published", gpt),
  tier("GPT-5 minus E (HGC >= 3)", gpt & !(d$cat_key %in% "E")),
  tier("GPT-5 minus E and D", gpt & !(d$cat_key %in% c("E", "D"))),
  tier("GPT-5 minus E, D and A (germline only, Minikel-comparable)", gpt & !(d$cat_key %in% c("E", "D", "A"))),
  tier("Both + B (germline confirmed at the indication)", d$group == "BOTH" | d$cat_key %in% "B"))

# ---------------- post-cutoff 1,711 ----------------
p <- fread(file.path(out, "setdiff_pairs_postcutoff.tsv"), data.table = FALSE, na.strings = c("", "NA"))
for (s in c("launched", "admin_only", "oncology", "A_strict", "ot_germline", "ot_somatic")) p[[s]] <- lg(p[[s]])
rr_vs <- function(f, ref) {
  a <- sum(p$launched[f]); n <- sum(f); b <- sum(p$launched[ref]); N <- sum(ref)
  r <- (a / n) / (b / N); se <- sqrt(1 / a - 1 / n + 1 / b - 1 / N)
  tibble(n = n, launched = a, launch_pct = round(100 * a / n, 1), RR_vs_neither = if (a == 0) "0 (not estimable)" else fmt(r, r * exp(-1.96 * se), r * exp(1.96 * se)),
         fisher_p = signif(fisher.test(matrix(c(a, n - a, b, N - b), 2))$p.value, 2))
}
pn <- p$group == "NEITHER"
prow <- list()
for (k in c("A", "B", "C", "D", "E")) {
  f <- p$group == "GPT_ONLY" & p$cat_key %in% k
  prow[[k]] <- bind_cols(tibble(stratum = unique(p$category[f])), rr_vs(f, pn))
}
for (g in c("GPT_ONLY", "BOTH", "HUMAN_ONLY")) prow[[g]] <- bind_cols(tibble(stratum = paste0("[ref] ", g)), rr_vs(p$group == g, pn))
prow[["NEITHER"]] <- tibble(stratum = "[ref] NEITHER", n = sum(pn), launched = sum(p$launched[pn]),
                            launch_pct = round(100 * mean(p$launched[pn]), 1), RR_vs_neither = "", fisher_p = NA)
tpc <- bind_rows(prow)
# pooled germline categories B-D (too small one by one)
fBD <- p$group == "GPT_ONLY" & p$cat_key %in% c("B", "C", "D")
tpc <- bind_rows(tpc, bind_cols(tibble(stratum = "B+C+D germline (pooled)"), rr_vs(fBD, pn)))

fwrite(t13, file.path(out, "setdiff_13k.tsv"), sep = "\t")
fwrite(tiers, file.path(out, "setdiff_tiers_13k.tsv"), sep = "\t")
fwrite(tpc, file.path(out, "setdiff_postcutoff.tsv"), sep = "\t")
options(width = 250)
cat("13k: GPT-5-only categories vs NEITHER\n"); print(as.data.frame(t13))
cat(sprintf("\nSomatic (A): independent somatic record or agent-backed at the indication: %d/%d (%.0f%%)\n",
            sum(som_conf), length(som_conf), 100 * mean(som_conf)))
cat("\n13k: tiers (vs all other pairs)\n"); print(as.data.frame(tiers))
cat("\nPost-cutoff 1,711: launch rate vs NEITHER\n"); print(as.data.frame(tpc))
