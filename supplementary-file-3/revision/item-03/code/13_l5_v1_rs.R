# Item #3, L5 v1: RS (Minikel advancement_rr, verbatim) for original vs adjudicated verdicts and verification tiers.
# Run from repo root:  Rscript revision/item-03/code/13_l5_v1_rs.R
suppressPackageStartupMessages({
  library(data.table); library(dplyr); library(tidyr); library(binom); library(DescTools); library(glue)
})
source("revision/item-06/code/minikel_functions.R")
outdir <- "revision/item-03/results"
base <- fread("data/pp_13k.tsv", data.table = FALSE)
l5   <- fread(file.path(outdir, "L5_v1.tsv"), data.table = FALSE)
sup  <- c("Strong", "Very Strong")
rs_run <- function(df, flag, label, run) {
  df$target_status <- ifelse(df[[flag]], "genetically supported target", "unsupported target")
  advancement_rr(df) %>% as.data.frame() %>% filter(phase != "Preclinical") %>%
    transmute(run, classifier = label, n_flagged = sum(df[[flag]]),
              transition = recode(as.character(phase), I = "I->II", II = "II->III", III = "III->Launch",
                                  `I-Launch` = "I->Launch"),
              x_yes, n_yes, x_no, n_no, RS = rs_mean, RS_l95 = rs_l, RS_u95 = rs_u)
}
res <- list()
for (r in c("stream", "batch")) {
  d <- base %>% left_join(l5 %>% filter(run == r) %>% rename(uid = pair), by = "uid")
  stopifnot(nrow(d) == 13022, !any(is.na(d$orig_verdict)))
  d <- d %>% mutate(HUMAN = target_status == "genetically supported target",
                    ORIG = orig_verdict %in% sup, ADJ = adj_verdict %in% sup,
                    TIER_A = ADJ & tier == "A_verified", TIER_BC = ADJ & tier != "A_verified",
                    CHANGED = ORIG & !ADJ)
  if (r == "stream") res[[length(res) + 1]] <- rs_run(d, "HUMAN", "Human curation (Minikel)", r)
  res[[length(res) + 1]] <- rs_run(d, "ORIG", "ICES original", r)
  res[[length(res) + 1]] <- rs_run(d, "ADJ", "ICES adjudicated (L5 v1)", r)
  res[[length(res) + 1]] <- rs_run(d, "TIER_A", "  adjudicated & tier A (verified)", r)
  res[[length(res) + 1]] <- rs_run(d, "TIER_BC", "  adjudicated & tier B/C", r)
  if (sum(d$CHANGED) > 0) res[[length(res) + 1]] <- rs_run(d, "CHANGED", "  stratum: supported -> lowered", r)
}
rs <- bind_rows(res)
fwrite(rs, file.path(outdir, "L5_v1_rs.tsv"), sep = "\t")
fmt <- rs %>% filter(transition == "I->Launch") %>%
  mutate(RS = sprintf("%.2f [%.2f-%.2f]", RS, RS_l95, RS_u95), launched = glue("{x_yes}/{n_yes}")) %>%
  select(run, classifier, n_flagged, launched, RS)
print(fmt, row.names = FALSE)
