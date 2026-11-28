#!/usr/bin/env Rscript
# Phase 3: imputeTS baseline for OptiTrack 3D marker reconstruction.
# This script performs statistical imputation; it does not train neural network weights.
# Usage: Rscript Phase3_imputeTS_runner.R masked_cases.csv predictions.csv timings.csv

args <- commandArgs(trailingOnly = TRUE)  # Read the paths supplied by the Python benchmark.
if (length(args) != 3L) stop("Usage: Rscript script.R input.csv predictions.csv timings.csv")  # Require an explicit input and two output files.
if (!requireNamespace("imputeTS", quietly = TRUE)) {  # Verify the actual CRAN imputeTS package is installed.
  stop('Package imputeTS not installed. Run: Rscript -e "install.packages(\'imputeTS\', repos=\'https://cloud.r-project.org\')"')
}

input_file <- args[[1L]]  # Receive only masked coordinates, never hidden ground truth.
output_file <- args[[2L]]  # Write predicted hidden coordinates for all methods.
timing_file <- args[[3L]]  # Write model-specific runtime and failure diagnostics.
d <- utils::read.csv(input_file, na.strings = c("", "NA"), stringsAsFactors = FALSE)  # Load the masked time series.
required <- c("case_id", "frame_index", "x", "y", "z", "hidden")  # Define the exact Python-to-R data contract.
if (!all(required %in% names(d))) stop("Input CSV is missing required columns")  # Refuse malformed input.
if (nrow(d) < 1L) stop("Input CSV contains no cases")  # Refuse an empty benchmark.
methods <- c("imputeTS_linear", "imputeTS_spline", "imputeTS_kalman", "imputeTS_locf")  # Register the four statistical baselines.

impute_one <- function(series, method) {  # Apply one native imputeTS algorithm to one coordinate axis.
  if (method == "imputeTS_linear") {  # Perform ordinary linear interpolation.
    return(imputeTS::na_interpolation(series, option = "linear"))
  }
  if (method == "imputeTS_spline") {  # Fit a smooth spline through the observed samples.
    return(imputeTS::na_interpolation(series, option = "spline"))
  }
  if (method == "imputeTS_kalman") {  # Fit a structural time series model and smooth with a Kalman smoother.
    return(imputeTS::na_kalman(series, model = "StructTS", smooth = TRUE))
  }
  if (method == "imputeTS_locf") {  # Carry earlier values forward without filling leading NAs from future observations.
    return(imputeTS::na_locf(series, option = "locf", na_remaining = "keep"))
  }
  stop(paste("Unknown method:", method))  # Reject unexpected method names.
}

by_case <- split(d, d$case_id, drop = TRUE)  # Process each fixed-duration validation example independently.
prediction_blocks <- vector("list", length(by_case) * length(methods))  # Preallocate per-case prediction results.
timing_blocks <- vector("list", length(by_case) * length(methods))  # Preallocate per-case runtime results.
k <- 0L  # Track the position in the result lists.
for (case_id in names(by_case)) {  # Visit one masked marker trajectory at a time.
  case <- by_case[[case_id]]  # Recover all 120 frames of a single selected marker.
  case <- case[order(case$frame_index), , drop = FALSE]  # Restore original temporal order.
  if (anyDuplicated(case$frame_index)) stop(paste("Duplicate frame index:", case_id))  # Reject duplicate samples.
  target <- which(as.integer(case$hidden) == 1L)  # Evaluate only artificially hidden frames.
  if (length(target) == 0L) stop(paste("Case has no synthetic occlusion:", case_id))  # Ensure there is something to reconstruct.
  observations <- as.matrix(case[, c("x", "y", "z"), drop = FALSE])  # Extract one marker's three observed coordinate axes.
  storage.mode(observations) <- "double"  # Use numerical doubles for the native R time series algorithms.
  if (any(is.finite(observations[target, , drop = FALSE]))) {  # Detect accidental hidden-label leakage into imputation inputs.
    stop(paste("Hidden ground-truth coordinate leaked to R:", case_id))
  }
  for (method in methods) {  # Apply each baseline to exactly the same masked time series.
    k <- k + 1L  # Reserve a new result-block position.
    t_start <- proc.time()[["elapsed"]]  # Start timing the baseline without CSV overhead.
    predicted <- matrix(NA_real_, nrow = nrow(case), ncol = 3L)  # Preserve NA when a method cannot reconstruct a coordinate.
    errors <- character()  # Collect explicit method/axis errors without silently switching methods.
    for (axis in seq_len(3L)) {  # Impute X, Y and Z separately because imputeTS is univariate.
      result <- tryCatch(  # Keep benchmarking even when a particular imputation fails.
        suppressWarnings(impute_one(observations[, axis], method)),
        error = function(e) {  # Keep a missing prediction rather than inventing a fallback value.
          errors <<- c(errors, paste0(colnames(observations)[axis], ": ", conditionMessage(e)))
          return(rep(NA_real_, nrow(case)))
        }
      )
      if (length(result) != nrow(case)) {  # Never accept an imputation method that changes the time-series length.
        errors <- c(errors, paste0(colnames(observations)[axis], ": changed sequence length"))
      } else {
        predicted[, axis] <- as.numeric(result)  # Keep the 3D coordinate estimate at every original frame.
      }
    }
    elapsed_s <- proc.time()[["elapsed"]] - t_start  # Measure the fitting/imputation time for this method and case.
    reconstructed <- predicted[target, , drop = FALSE]  # Return only hidden-frame predictions to Python.
    covered <- rowSums(is.finite(reconstructed)) == 3L  # Count a 3D position only when all axes are predicted.
    prediction_blocks[[k]] <- data.frame(  # Create a tidy table for direct matching with hidden ground truth in Python.
      case_id = rep(case_id, length(target)), method = rep(method, length(target)),
      frame_index = as.integer(case$frame_index[target]),
      pred_x = reconstructed[, 1L], pred_y = reconstructed[, 2L], pred_z = reconstructed[, 3L],
      stringsAsFactors = FALSE
    )
    timing_blocks[[k]] <- data.frame(  # Record runtime, coverage, and errors for auditing.
      case_id = case_id, method = method, runtime_s = as.numeric(elapsed_s),
      hidden_triplets = length(target), covered_triplets = sum(covered),
      error_message = paste(errors, collapse = " | "), stringsAsFactors = FALSE
    )
  }
}

predictions <- do.call(rbind, prediction_blocks)  # Combine each method's reconstructed XYZ values.
timings <- do.call(rbind, timing_blocks)  # Combine time and error reports without discarding failures.
utils::write.csv(predictions, output_file, row.names = FALSE, na = "")  # Export missing predictions as empty CSV fields.
utils::write.csv(timings, timing_file, row.names = FALSE, na = "")  # Export traceable runtime and exceptions.
cat("imputeTS version:", as.character(utils::packageVersion("imputeTS")), "\n")  # Report the installed package version.
cat("Cases:", length(by_case), "| Predictions:", nrow(predictions), "| Method runs:", nrow(timings), "\n")  # Confirm benchmark completeness.
