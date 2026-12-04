# ------------------------------------------------------------------------------
# Item #3, L5 draft: does adjudication keep (or improve) the clinical signal?
# Relative success (RS) with Minikel et al.'s advancement_rr() (verbatim, via
# revision/item-06/code/minikel_functions.R), same base table as the manuscript.
# Run from repo root:  Rscript revision/item-03/code/07_l5_rs.R
# ------------------------------------------------------------------------------
suppressPackageStartupMessages({
  library(data.table); library(dplyr); library(tidyr); library(binom); library(DescTools); library(glue)
})
source("revision/item-06/code/minikel_functions.R")
outdir <- "revision/item-03/results"

base <- fread("data/pp_13k.tsv", data.table = FALSE)
l5   <- fread(file.path(outdir, "L5_draft.tsv"), data.table = FALSE)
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
  x <- l5 %>% filter(run == r) %>% rename(uid = pair)
  d <- base %>% left_join(x, by = "uid")
  stopifnot(nrow(d) == 13022, !any(is.na(d$orig_verdict)))
  d <- d %>% mutate(
    HUMAN = target_status == "genetically supported target",
    ORIG = orig_verdict %in% sup, A = A_verdict %in% sup, B = B_verdict %in% sup, S = S_verdict %in% sup,
    KEPT_A = ORIG & A, CAPPED_A = ORIG & !A)
  if (r == "stream") res[[length(res) + 1]] <- rs_run(d, "HUMAN", "Human curation (Minikel)", r)
  res[[length(res) + 1]] <- rs_run(d, "ORIG", "ICES original", r)
  res[[length(res) + 1]] <- rs_run(d, "A", "ICES adjudicated A (main)", r)
  res[[length(res) + 1]] <- rs_run(d, "B", "ICES adjudicated B (stricter)", r)
  res[[length(res) + 1]] <- rs_run(d, "S", "ICES adjudicated S (no ancestor map)", r)
  res[[length(res) + 1]] <- rs_run(d, "KEPT_A", "  stratum: supported and kept by A", r)
  res[[length(res) + 1]] <- rs_run(d, "CAPPED_A", "  stratum: supported but capped by A", r)
}
rs <- bind_rows(res)
fwrite(rs, file.path(outdir, "L5_draft_rs.tsv"), sep = "\t")
fmt <- rs %>% filter(transition == "I->Launch") %>%
  mutate(RS = sprintf("%.2f [%.2f-%.2f]", RS, RS_l95, RS_u95), launched = glue("{x_yes}/{n_yes}")) %>%
  select(run, classifier, n_flagged, launched, RS)
print(fmt, row.names = FALSE)
