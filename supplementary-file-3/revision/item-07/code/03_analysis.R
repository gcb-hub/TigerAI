# ------------------------------------------------------------------------------
# Item #7 (Reviewer 2, comment 4): are the extra T-I pairs that GPT-5 supports (and human curation does not)
# real evidence or false positives?  Free, offline.
#
# Run from repo root:  Rscript revision/item-07/code/03_analysis.R
# Input: revision/item-07/results/pairs_13k.tsv (02_build.py); post-cutoff cohort from item #5.
#
# RS = Minikel et al. advancement_rr() verbatim (revision/item-05/code/minikel_functions.R).
# Odds ratios (OR): Minikel's pipeline has no support-x-success OR (its ORs are GWAS effect sizes and a therapy-area
# Fisher test), so we use the same 2x2 counts as RS:
#   * per phase transition: Fisher exact OR (I->II, II->III, III->Launched)
#   * concluded programmes (launched vs ended; active programmes excluded): Fisher OR, and a logistic model
#     launched ~ group + oncology (GPT-only pairs are 58% oncology vs 12% for 'both')
# Comparators:
#   * 'vs rest'    = manuscript Fig. 2D (each stratum vs all other pairs) -- reproduced as a check
#   * 'vs neither' = each stratum vs pairs supported by NEITHER method (cleaner: the rest contains 'both')
# ------------------------------------------------------------------------------
suppressPackageStartupMessages({
  library(data.table); library(dplyr); library(tidyr); library(binom); library(DescTools); library(glue)
})
source("revision/item-05/code/minikel_functions.R")
out <- "revision/item-07/results"
d <- fread(file.path(out, "pairs_13k.tsv"), data.table = FALSE, na.strings = c("", "NA"))
lg <- function(x) ifelse(is.na(x), NA, x %in% c(TRUE, "True", "TRUE"))
for (s in c("succ_p_1", "succ_1_2", "succ_2_3", "succ_3_a")) d[[s]] <- lg(d[[s]])
for (s in grep("^(ot_(mendelian|gwas|burden|somatic|animal|germline|human_any|minikel_type|not_minikel|cancer_gene_census|eva|eva_somatic|clingen|gene2phenotype|genomics_england|orphanet|uniprot_literature|uniprot_variants|intogen)|drug_kw_reasoning|A_strict|A_strict_nollm|oncology|hgc_any_paper_post_freeze|hgc_non_minikel_resource)$", names(d), value = TRUE))
  d[[s]] <- lg(d[[s]])
d$genetic_insight <- "any"
GROUPS <- c(BOTH = "Both", GPT_ONLY = "GPT-5 only", HUMAN_ONLY = "Human only")
TR <- c(I = "Phase I -> II", II = "Phase II -> III", III = "Phase III -> Launched", `I-Launch` = "Phase I -> Launched")

rs_flag <- function(df, flag) {
  df$target_status <- ifelse(flag, "genetically supported target", "unsupported target")
  advancement_rr(df) %>% as.data.frame() %>% filter(phase != "Preclinical")
}
fisher_row <- function(xs, ns, xu, nu) {
  if (ns == 0 || nu == 0) return(c(OR = NA, OR_l95 = NA, OR_u95 = NA, p = NA))
  ft <- fisher.test(matrix(c(xs, ns - xs, xu, nu - xu), 2))
  c(OR = unname(ft$estimate), OR_l95 = ft$conf.int[1], OR_u95 = ft$conf.int[2], p = ft$p.value)
}
# one stratum (flag) vs a reference set (ref); df rows outside flag|ref are dropped
compare <- function(df, flag, ref, label, comparator) {
  s <- df[flag | ref, ]; f <- flag[flag | ref]
  rr <- rs_flag(s, f)
  per <- rr %>% rowwise() %>% mutate(
    fr = list(if (phase == "I-Launch") c(OR = NA, OR_l95 = NA, OR_u95 = NA, p = NA) else fisher_row(x_yes, n_yes, x_no, n_no))) %>%
    ungroup() %>%
    transmute(stratum = label, comparator, transition = TR[as.character(phase)],
              n_stratum = sum(f), n_ref = sum(!f),
              success_stratum = x_yes, total_stratum = n_yes, success_ref = x_no, total_ref = n_no,
              RS = rs_mean, RS_l95 = rs_l, RS_u95 = rs_u,
              OR = sapply(fr, `[`, "OR"), OR_l95 = sapply(fr, `[`, "OR_l95"), OR_u95 = sapply(fr, `[`, "OR_u95"),
              fisher_p = sapply(fr, `[`, "p"))
  # concluded programmes: launched vs ended
  cc <- s$outcome != "active"; y <- s$outcome[cc] == "launched"; ff <- f[cc]
  fo <- fisher_row(sum(y & ff), sum(ff), sum(y & !ff), sum(!ff))
  conc <- tibble(stratum = label, comparator, transition = "Concluded programmes: launched vs ended",
                 n_stratum = sum(f), n_ref = sum(!f),
                 success_stratum = sum(y & ff), total_stratum = sum(ff), success_ref = sum(y & !ff), total_ref = sum(!ff),
                 RS = (sum(y & ff) / sum(ff)) / (sum(y & !ff) / sum(!ff)), RS_l95 = NA, RS_u95 = NA,
                 OR = fo[["OR"]], OR_l95 = fo[["OR_l95"]], OR_u95 = fo[["OR_u95"]], fisher_p = fo[["p"]])
  bind_rows(per, conc)
}
fmt <- function(m, l, u, dg = 2) ifelse(is.na(m), "", glue("{formatC(m, dg, format='f')} ({formatC(l, dg, format='f')}-{formatC(u, dg, format='f')})"))

# ---- 1. Main table: strata vs rest (Fig. 2D check) and vs neither -----------------------------------
main <- bind_rows(
  lapply(names(GROUPS), function(g) compare(d, d$group == g, d$group != g, GROUPS[[g]], "vs rest (Fig. 2D)")),
  lapply(names(GROUPS), function(g) compare(d, d$group == g, d$group == "NEITHER", GROUPS[[g]], "vs neither")),
  list(compare(d, d$HUMAN %in% TRUE | d$HUMAN == "True", !(d$HUMAN %in% TRUE | d$HUMAN == "True"), "Human (all)", "vs unsupported"),
       compare(d, d$GPT %in% TRUE | d$GPT == "True", !(d$GPT %in% TRUE | d$GPT == "True"), "GPT-5 (all)", "vs unsupported")))
fwrite(main, file.path(out, "rs_or_by_group.tsv"), sep = "\t")
chk <- main %>% filter(comparator == "vs rest (Fig. 2D)", transition == "Phase I -> Launched")
stopifnot(isTRUE(all.equal(round(chk$RS, 2), c(3.33, 2.22, 1.74))))   # manuscript Fig. 2D

# ---- 2. Logistic model on concluded programmes -------------------------------------------------------
cc <- d %>% filter(outcome != "active") %>%
  mutate(launched = outcome == "launched", group = relevel(factor(group), ref = "NEITHER"))
fit <- function(fm, lab) {
  m <- glm(fm, data = cc, family = binomial)
  ci <- suppressMessages(confint.default(m))
  tibble(model = lab, term = names(coef(m)), OR = exp(coef(m)), OR_l95 = exp(ci[, 1]), OR_u95 = exp(ci[, 2]),
         p = summary(m)$coefficients[, 4]) %>% filter(term != "(Intercept)")
}
logit <- bind_rows(fit(launched ~ group, "launched ~ group"),
                   fit(launched ~ group + oncology, "launched ~ group + oncology"),
                   fit(launched ~ group * oncology, "launched ~ group * oncology"))
fwrite(logit, file.path(out, "logit_concluded.tsv"), sep = "\t")

# ---- 3. Inside GPT-5-only: which kinds of extra pairs carry the signal? -------------------------------
gp <- d$group == "GPT_ONLY"; nei <- d$group == "NEITHER"
strat <- list(
  minikel_sim_band   = "Minikel: best similarity of gene's associations to the indication",
  primary_class      = "Evidence class GPT-5 relied on (item #5)",
  oncology           = "Oncology indication",
  ot_human_any       = "Open Targets (current) has a human-genetic record at the indication",
  ot_germline        = "Open Targets germline record (Mendelian/GWAS/burden) at the indication",
  ot_somatic         = "Open Targets somatic record (IntOGen/CGC) at the indication",
  A_strict           = "Item #3 verification: >=1 HGC claim backed by a gene+indication record",
  hgc_any_paper_post_freeze = "Cites a human-genetics paper published 2023+ (after Minikel data freeze)",
  miss_reason        = "Why the benchmark missed it (mutually exclusive)",
  drug_kw_reasoning  = "Leakage flag: drug/trial keywords in GPT-5 reasoning summary",
  verdict            = "GPT-5 verdict")
inside <- bind_rows(lapply(names(strat), function(v) {
  lv <- sort(unique(as.character(d[[v]][gp])), na.last = TRUE)
  bind_rows(lapply(lv, function(l) {
    f <- gp & (if (is.na(l)) is.na(d[[v]]) else as.character(d[[v]]) %in% l)
    r <- compare(d, f, nei, paste0(v, " = ", l), "vs neither") %>%
      filter(transition %in% c("Phase I -> Launched", "Concluded programmes: launched vs ended"))
    r %>% mutate(feature = v, feature_label = strat[[v]], level = l,
                 launched = sum(d$outcome[f] == "launched"), ended = sum(d$outcome[f] == "ended"),
                 active = sum(d$outcome[f] == "active"))
  }))
}))
fwrite(inside, file.path(out, "gpt_only_strata.tsv"), sep = "\t")

# ---- 4. Is GPT-5 just a looser similarity threshold?  Minikel support at relaxed thresholds ----------
thr <- bind_rows(lapply(c(0.8, 0.7, 0.6, 0.5), function(t) {
  f <- !is.na(d$similarity) & d$similarity >= t
  r <- compare(d, f, !f, glue("Minikel sim >= {t}"), "vs unsupported") %>% filter(transition == "Phase I -> Launched")
  r %>% mutate(threshold = t, n_supported = sum(f), launched_supported = sum(d$outcome[f] == "launched"))
}))
# matched coverage: top-N GPT-5 by ICES (N = Minikel count at each threshold), the same comparison as item #6
thr_m <- bind_rows(lapply(seq_len(nrow(thr)), function(i) {
  n <- thr$n_supported[i]; o <- order(-d$ICES, d$uid); f <- rep(FALSE, nrow(d)); f[o[seq_len(min(n, nrow(d)))]] <- TRUE
  compare(d, f, !f, glue("GPT-5 top-{n} by ICES"), "vs unsupported") %>% filter(transition == "Phase I -> Launched") %>%
    mutate(threshold = thr$threshold[i], n_supported = n, launched_supported = sum(d$outcome[f] == "launched"))
}))
fwrite(bind_rows(thr, thr_m), file.path(out, "relaxed_threshold.tsv"), sep = "\t")

# ---- 5. Independent check rates by group (precision proxy) -------------------------------------------
chkcols <- c(ot_human_any = "Open Targets human-genetic record at the indication (any)",
             ot_minikel_type = "  in a resource Minikel used (GWAS credible sets / burden / IntOGen)",
             ot_not_minikel = "  in a resource Minikel did not use",
             ot_germline = "  germline (Mendelian/GWAS/burden)", ot_mendelian = "    Mendelian (ClinVar/ClinGen/G2P/PanelApp/Orphanet/UniProt)",
             ot_eva = "      ClinVar germline", ot_gwas = "    GWAS credible sets", ot_burden = "    burden",
             ot_somatic = "  somatic (IntOGen/CGC/ClinVar somatic)", ot_intogen = "    IntOGen",
             ot_cancer_gene_census = "    Cancer Gene Census", ot_animal = "Open Targets mouse (IMPC) record (not human genetics)",
             A_strict = "Item #3 A_strict (GPT-5 cited a gene+indication record)",
             hgc_any_paper_post_freeze = "Cites a human-genetics paper published 2023+")
rates <- bind_rows(lapply(names(chkcols), function(v) {
  d %>% group_by(group) %>% summarize(n = n(), k = sum(.data[[v]] %in% TRUE), .groups = "drop") %>%
    mutate(check = chkcols[[v]], var = v, pct = 100 * k / n,
           ci = binom.confint(k, n, methods = "wilson")[, c("lower", "upper")] * 100)
})) %>% mutate(pct_l95 = ci$lower, pct_u95 = ci$upper) %>% select(-ci)
fwrite(rates, file.path(out, "check_rates_by_group.tsv"), sep = "\t")

# ---- 6. Post-cutoff cohort (item #5): same strata vs neither -----------------------------------------
pc <- fread("revision/item-05/results/compiled/post_cutoff_compiled.tsv", data.table = FALSE, na.strings = c("", "NA"))
pc <- pc[!is.na(pc$verdict) & pc$genetic_insight != "none" & !is.na(pc$phase_main), ]
for (s in c("succ_p_1", "succ_1_2", "succ_2_3", "succ_3_a")) pc[[s]] <- lg(pc[[paste0(s, "_main")]])
pc$ti_uid <- pc$uid; pc$genetic_insight <- "any"
H <- lg(pc$human_supported) %in% TRUE; G <- pc$verdict %in% c("Strong", "Very Strong")
pc$group <- ifelse(H & G, "BOTH", ifelse(G, "GPT_ONLY", ifelse(H, "HUMAN_ONLY", "NEITHER")))
pc$outcome <- ifelse(pc$phase_main == "Launched", "launched",
                     ifelse(pc$`Current Development Status` == "historical", "ended", "active"))
post <- bind_rows(lapply(names(GROUPS), function(g)
  compare(pc, pc$group == g, pc$group == "NEITHER", GROUPS[[g]], "vs neither (post-cutoff)")))
fwrite(post, file.path(out, "rs_or_post_cutoff.tsv"), sep = "\t")

# ---- 7. Sensitivity: require human-genetic causality (HGC >= 3) for a GPT-5 'supported' call -------------
# Pairs whose Strong verdict rests on biological coherence with weak human genetics (HGC < 3) are the candidate
# 'false positives' in the human-genetics sense (e.g. IL17A-psoriatic arthritis, PTGS2-fever, PDCD1-melanoma).
hg <- d$HGC >= 3
sens <- bind_rows(
  compare(d, d$group == "GPT_ONLY" & hg, d$group == "NEITHER", "GPT-5 only, HGC >= 3", "vs neither"),
  compare(d, d$group == "GPT_ONLY" & !hg, d$group == "NEITHER", "GPT-5 only, HGC < 3", "vs neither"),
  compare(d, d$group == "GPT_ONLY" & !grepl("^4", d$miss_reason), d$group == "NEITHER",
          "GPT-5 only, independent record or related Minikel trait (reasons 1-3)", "vs neither"),
  compare(d, (d$GPT %in% c(TRUE, "True")) & hg, !((d$GPT %in% c(TRUE, "True")) & hg), "GPT-5 (all), HGC >= 3", "vs unsupported"),
  compare(d, d$GPT %in% c(TRUE, "True"), !(d$GPT %in% c(TRUE, "True")), "GPT-5 (all), as published", "vs unsupported"),
  compare(d, d$HUMAN %in% c(TRUE, "True"), !(d$HUMAN %in% c(TRUE, "True")), "Human (all)", "vs unsupported")) %>%
  filter(transition %in% c("Phase I -> Launched", "Concluded programmes: launched vs ended"))
fwrite(sens, file.path(out, "sensitivity_hgc.tsv"), sep = "\t")

# ---- summary ------------------------------------------------------------------------------------------
sink(file.path(out, "summary.txt"))
cat("Item #7 -- GPT-5-only pairs: evidence extraction or false positives?\n\n")
cat("Groups (13,022 pairs):\n"); print(table(d$group, d$outcome))
show <- function(x) x %>% mutate(RS = fmt(RS, RS_l95, RS_u95), OR = fmt(OR, OR_l95, OR_u95),
                                 counts = glue("{success_stratum}/{total_stratum} vs {success_ref}/{total_ref}"),
                                 p = formatC(fisher_p, 2, format = "g")) %>%
  select(stratum, comparator, transition, counts, RS, OR, p) %>% as.data.frame()
cat("\n1. RS and OR by agreement stratum (13k)\n"); print(show(main), right = FALSE)
cat("\n2. Logistic regression, concluded programmes (launched vs ended)\n")
print(logit %>% mutate(OR = fmt(OR, OR_l95, OR_u95), p = formatC(p, 2, format = "g")) %>% as.data.frame(), right = FALSE)
cat("\n3. Inside GPT-5-only (vs neither)\n")
print(inside %>% mutate(RS = fmt(RS, RS_l95, RS_u95), OR = fmt(OR, OR_l95, OR_u95)) %>%
        select(feature, level, transition, n_stratum, launched, ended, active, RS, OR) %>% as.data.frame(), right = FALSE)
cat("\n4. Relaxed Minikel similarity threshold vs GPT-5 at matched coverage (I->Launch vs unsupported)\n")
print(bind_rows(thr, thr_m) %>% mutate(RS = fmt(RS, RS_l95, RS_u95)) %>%
        select(stratum, threshold, n_supported, launched_supported, RS) %>% as.data.frame(), right = FALSE)
cat("\n5. Independent-check rates by group (%)\n")
print(rates %>% mutate(v = glue("{formatC(pct, 1, format='f')} ({k}/{n})")) %>% select(check, group, v) %>%
        pivot_wider(names_from = group, values_from = v) %>% as.data.frame(), right = FALSE)
cat("\n6. Post-cutoff cohort (item #5), strata vs neither\n"); print(show(post), right = FALSE)
cat("\n7. Sensitivity: require HGC >= 3\n"); print(show(sens), right = FALSE)
sink()
cat(readLines(file.path(out, "summary.txt")), sep = "\n")
