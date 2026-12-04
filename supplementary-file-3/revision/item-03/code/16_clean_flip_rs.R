# Item #3, gaps #2 and #3: RS (Minikel advancement_rr, verbatim) for
#   (a) strict verification tiers from 14_clean.py (gene AND indication), per run
#   (b) pair-level rules that resolve run-to-run flips (15_flips.py)
# Run from repo root:  Rscript revision/item-03/code/16_clean_flip_rs.R
suppressPackageStartupMessages({
  library(data.table); library(dplyr); library(tidyr); library(binom); library(DescTools); library(glue)
})
source("revision/item-06/code/minikel_functions.R")
outdir <- "revision/item-03/results"
base <- fread("data/pp_13k.tsv", data.table = FALSE)
oc   <- fread(file.path(outdir, "clean/outputs_clean.tsv"), data.table = FALSE)
pp   <- fread(file.path(outdir, "flips/pairs.tsv"), data.table = FALSE)
sup  <- c("Strong", "Very Strong")

rs_run <- function(df, flag, label, group) {
  df$target_status <- ifelse(df[[flag]], "genetically supported target", "unsupported target")
  advancement_rr(df) %>% as.data.frame() %>% filter(phase != "Preclinical") %>%
    transmute(group, classifier = label, n_flagged = sum(df[[flag]]),
              transition = recode(as.character(phase), I = "I->II", II = "II->III", III = "III->Launch",
                                  `I-Launch` = "I->Launch"),
              x_yes, n_yes, x_no, n_no, RS = rs_mean, RS_l95 = rs_l, RS_u95 = rs_u)
}
res <- list()
add <- function(d, flag, label, group) res[[length(res) + 1]] <<- rs_run(d, flag, label, group)

# ---- (a) strict tiers, per run
for (r in c("stream", "batch")) {
  d <- base %>% left_join(oc %>% filter(run == r) %>% rename(uid = pair), by = "uid")
  stopifnot(nrow(d) == 13022, !any(is.na(d$adj_verdict)))
  d <- d %>% mutate(ADJ = adj_verdict %in% sup,
                    S  = ADJ & as.logical(A_strict),       S_NOT  = ADJ & !as.logical(A_strict),
                    SN = ADJ & as.logical(A_strict_nollm), SN_NOT = ADJ & !as.logical(A_strict_nollm))
  add(d, "ADJ", "ICES adjudicated (L5 v1)", glue("strict tier: {r}"))
  add(d, "S", "  & A_strict (gene AND indication)", glue("strict tier: {r}"))
  add(d, "S_NOT", "  & not A_strict", glue("strict tier: {r}"))
  if (r == "stream") {
    add(d, "SN", "  & A_strict, no LLM route", glue("strict tier: {r}"))
    add(d, "SN_NOT", "  & not A_strict, no LLM route", glue("strict tier: {r}"))
  }
}

# ---- (b) pair-level flip rules
d <- base %>% left_join(pp %>% rename(uid = pair), by = "uid")
stopifnot(nrow(d) == 13022, !any(is.na(d$cls)))
d <- d %>% mutate(
  STREAM = sup_stream, BATCH = sup_batch,
  BOTH = cls == "both", EITHER = cls != "neither", MEAN = sup_mean,
  VER_PAIR = as.logical(A_strict_nollm_stream) | as.logical(A_strict_nollm_batch),
  FLIP = cls == "flip", FLIP_VER = FLIP & VER_PAIR, FLIP_UNVER = FLIP & !VER_PAIR,
  BOTH_OR_FLIPVER = BOTH | FLIP_VER)
g <- "pair-level (both runs)"
add(d, "STREAM", "stream ICES >= 4 (manuscript)", g)
add(d, "BATCH", "batch ICES >= 4", g)
add(d, "BOTH", "supported in both runs (consensus)", g)
add(d, "EITHER", "supported in either run", g)
add(d, "MEAN", "mean ICES of the two runs >= 4", g)
add(d, "BOTH_OR_FLIPVER", "both, or flip with verified evidence", g)
add(d, "FLIP", "  stratum: flip pairs", g)
add(d, "FLIP_VER", "  stratum: flip, verified (either run A_strict, no LLM)", g)
add(d, "FLIP_UNVER", "  stratum: flip, not verified", g)

rs <- bind_rows(res)
fwrite(rs, file.path(outdir, "flips/clean_flip_rs.tsv"), sep = "\t")
fmt <- rs %>% filter(transition == "I->Launch") %>%
  mutate(RS = sprintf("%.2f [%.2f-%.2f]", RS, RS_l95, RS_u95), launched = glue("{x_yes}/{n_yes}")) %>%
  select(group, classifier, n_flagged, launched, RS)
print(fmt, row.names = FALSE)
