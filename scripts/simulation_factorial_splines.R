#!/usr/bin/env Rscript
# Paired bootstrap fitting; matches run_profile_splines.R's existing mgcv model.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L, requireNamespace("mgcv", quietly = TRUE))
root <- args[[1L]]
B <- as.integer(args[[2L]])
P <- as.integer(args[[3L]])
stopifnot(B > 0L, P > 0L)
pixels <- data.frame(x = rep(0:19, each = 10), y = rep(0:9, times = 20))
smooth <- mgcv::smoothCon(mgcv::s(x, y, bs = "tp", k = 20),
                          data = pixels, absorb.cons = FALSE)[[1L]]
stopifnot(identical(dim(smooth$X), c(200L, 20L)))
for (condition in c("null", "actual")) {
  xc <- file(file.path(root, "X.u8"), "rb")
  yc <- file(file.path(root, paste0("y_", condition, ".u8")), "rb")
  maps <- matrix(NA_real_, nrow = B, ncol = 200)
  diagnostics <- vector("list", B)
  for (b in seq_len(B)) {
    started <- proc.time()[["elapsed"]]
    bytes <- readBin(xc, "integer", n = P * 200L, size = 1L, signed = FALSE)
    y <- readBin(yc, "integer", n = P, size = 1L, signed = FALSE)
    stopifnot(length(bytes) == P * 200L, length(y) == P, length(unique(y)) == 2L)
    X <- matrix(bytes, nrow = P, ncol = 200, byrow = TRUE)
    Z <- X %*% smooth$X
    warnings_seen <- character()
    fit_error <- NULL
    fit <- tryCatch(withCallingHandlers(
      mgcv::gam(y ~ -1 + Z, data = list(y = y, Z = Z), family = binomial("logit"),
                paraPen = list(Z = list(smooth$S[[1L]], rank = as.integer(smooth$rank))),
                method = "GCV.Cp"),
      warning = function(w) {
        warnings_seen <<- c(warnings_seen, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ), error = function(e) { fit_error <<- conditionMessage(e); NULL })
    if (is.null(fit) || !isTRUE(fit$converged)) {
      # Persist before stopping: the Python runner copies these out of its tempdir.
      failure <- list(condition = condition, bootstrap_one_based = b,
                      zeros = sum(y == 0L), ones = sum(y == 1L),
                      warnings = unique(warnings_seen), error = fit_error,
                      iterations = if (is.null(fit)) NA else fit$iter,
                      maxit = mgcv::gam.control()$maxit,
                      smoothing = if (is.null(fit)) NA else fit$sp,
                      design_rank = qr(Z)$rank, session = sessionInfo())
      saveRDS(list(diagnostics = failure, X = X, y = y, smooth = smooth, fit = fit),
              file.path(root, "spline_failure.rds"))
      capture.output(str(failure), file = file.path(root, "spline_failure.txt"))
      stop(sprintf("Spline failure: condition=%s, bootstrap=%d (one-based), iterations=%s, zeros=%d, ones=%d; %s; %s",
                   condition, b, failure$iterations, failure$zeros, failure$ones,
                   paste(warnings_seen, collapse = " | "),
                   if (is.null(fit_error)) "did not converge" else fit_error))
    }
    beta <- drop(smooth$X %*% coef(fit))
    stopifnot(isTRUE(fit$converged), length(beta) == 200L, all(is.finite(beta)),
              length(fit$sp) == 1L, is.finite(fit$sp), fit$sp >= 0)
    maps[b, ] <- beta
    diagnostics[[b]] <- data.frame(bootstrap = b, smoothing = as.double(fit$sp),
      edf = sum(fit$edf), converged = fit$converged, boundary = isTRUE(fit$boundary),
      seconds = proc.time()[["elapsed"]] - started,
      warnings = paste(unique(warnings_seen), collapse = " | "))
    if (b %% 100L == 0L) {
      writeLines(sprintf("%s: %d/%d bootstrap fits completed at %s", condition, b, B, Sys.time()),
                 file.path(root, "spline_progress.txt"))
    }
  }
  close(xc)
  close(yc)
  write.table(maps, file.path(root, paste0("maps_", condition, ".csv")),
              sep = ",", row.names = FALSE, col.names = FALSE)
  write.csv(do.call(rbind, diagnostics),
            file.path(root, paste0("diagnostics_", condition, ".csv")), row.names = FALSE)
}
