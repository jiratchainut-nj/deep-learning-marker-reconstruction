#!/usr/bin/env Rscript
# Phase 4: Generate exact native imputeTS spline estimates for masked marker cases.
# Input contains observed XYZ and NA for every hidden / originally missing sample.
# Hidden ground truth is NEVER included in the R input.
# Usage: Rscript Phase4_imputeTS_spline_runner.R masked_cases.csv spline_predictions.csv case_diagnostics.csv
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Expected input.csv predictions.csv diagnostics.csv")
if (!requireNamespace("imputeTS", quietly = TRUE)) {
  stop("R package imputeTS missing; run install.packages('imputeTS')")
}
input <- utils::read.csv(args[[1L]], na.strings = c("NA", ""), stringsAsFactors = FALSE,
                         colClasses = c(case_id="character", frame_index="integer"))
required <- c("case_id", "frame_index", "x", "y", "z", "hidden")
if (!all(required %in% names(input))) stop("Missing input columns")
if (nrow(input) == 0L) stop("No cases to impute")
by_case <- split(input, input$case_id, drop = TRUE)
results <- vector("list", length(by_case))
diagnostics <- vector("list", length(by_case))
i <- 0L
for (id in names(by_case)) {
  i <- i + 1L
  d <- by_case[[id]]
  d <- d[order(d$frame_index), , drop = FALSE]
  if (anyDuplicated(d$frame_index)) stop(paste("Duplicate frame in case", id))
  hidden <- as.integer(d$hidden) == 1L
  if (!any(hidden)) stop(paste("No synthetic hidden samples:", id))
  xyz <- as.matrix(d[, c("x", "y", "z")]); storage.mode(xyz) <- "double"
  if (any(is.finite(xyz[hidden, , drop=FALSE]))) stop(paste("Hidden ground truth leaked:", id))
  pred <- matrix(NA_real_, nrow=nrow(d), ncol=3L)
  err <- character()
  t0 <- proc.time()[["elapsed"]]
  for (axis in seq_len(3L)) {
    v <- tryCatch(suppressWarnings(imputeTS::na_interpolation(xyz[, axis], option="spline")),
                  error=function(e) {
                    err <<- c(err, paste0(c("x", "y", "z")[axis], ": ", conditionMessage(e)))
                    rep(NA_real_, nrow(d))
                  })
    if (length(v) != nrow(d)) stop(paste("Wrong output length:", id))
    pred[, axis] <- as.numeric(v)
  }
  elapsed <- proc.time()[["elapsed"]] - t0
  covered <- rowSums(is.finite(pred[hidden, , drop=FALSE])) == 3L
  results[[i]] <- data.frame(case_id=rep(id, sum(hidden)), frame_index=d$frame_index[hidden],
                             pred_x=pred[hidden,1L], pred_y=pred[hidden,2L], pred_z=pred[hidden,3L],
                             stringsAsFactors=FALSE)
  diagnostics[[i]] <- data.frame(case_id=id, hidden_triplets=sum(hidden),
                                covered_triplets=sum(covered), runtime_s=elapsed,
                                error_message=paste(err, collapse=" | "), stringsAsFactors=FALSE)
}
utils::write.csv(do.call(rbind, results), args[[2L]], row.names=FALSE, na="")
utils::write.csv(do.call(rbind, diagnostics), args[[3L]], row.names=FALSE, na="")
cat("Native imputeTS version:", as.character(utils::packageVersion("imputeTS")), "\n")
cat("Processed", length(by_case), "cases with", sum(vapply(results, nrow, integer(1))), "hidden 3D samples\n")
