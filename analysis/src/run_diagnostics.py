"""Record statistical model results and distinguish failed or unstable fits."""

import json
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import norm


def bias_reduced_logistic(output, name, data, outcome, predictors):
    """Bias-reduced logistic fit with the Jeffreys penalty and approximate Wald CIs."""
    from statsmodels.formula.api import logit

    design = data.copy()
    if "Published_Year" in predictors:
        design["Published_Year"] = design["Published_Year"] - 2020
    terms = [col if pd.api.types.is_numeric_dtype(design[col]) else f"C({col})" for col in predictors]
    model = logit(f"{outcome} ~ {' + '.join(terms)}", data=design)
    x, y = np.asarray(model.exog), np.asarray(model.endog)
    if set(np.unique(y)) != {0., 1.} or np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("Outcome or design matrix does not identify the model")

    def parts(beta):
        z = x @ beta
        p = expit(z)
        w = expit(z) * expit(-z)
        info = (x.T * w) @ x
        return z, p, w, info

    def objective(beta):
        z, p, w, info = parts(beta)
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0:
            return np.inf, np.zeros(len(beta))
        leverage = w * np.einsum("ij,ji->i", x, np.linalg.solve(info, x.T))
        loglike = (y * z - np.logaddexp(0, z)).sum()
        adjusted = x.T @ (y - p + leverage * (.5 - p))
        return -(loglike + .5 * logdet), -adjusted

    result = minimize(objective, np.zeros(x.shape[1]), method="BFGS", jac=True,
                      options={"gtol": 1e-7, "maxiter": 1500})
    gradient = np.max(np.abs(objective(result.x)[1]))
    if not np.isfinite(gradient) or gradient > 1e-4:
        raise ValueError(f"Bias-reduced fit did not converge (maximum adjusted gradient: {gradient:g})")
    _, _, _, info = parts(result.x)
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    zcrit = norm.ppf(.975)
    result_table = pd.DataFrame({
        "coefficient": result.x, "approx_se": se,
        "approx_ci_95_low": result.x-zcrit*se, "approx_ci_95_high": result.x+zcrit*se,
        "approx_p": 2*norm.sf(abs(result.x/se)),
    }, index=model.exog_names)
    result_table.to_csv(output / f"{name}_bias_reduced.csv")
    return {"method": "Firth bias reduction", "n": len(y), "adjusted_gradient_max": float(gradient),
            "inference": "Approximate Wald intervals and p-values; report separately from unpenalized MLE"}


def save_model(output, name, fit, data, outcome, *model_args):
    predictors = model_args[-1]
    usable = data.dropna(subset=[outcome, *predictors])
    diagnostic = {"model": name, "candidate_n": len(data), "complete_case_n": len(usable),
                  "outcome_counts": usable[outcome].value_counts().to_dict()}
    summary_text = ""
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            result = fit(usable, outcome, *model_args)
            converged = bool(getattr(result, "mle_retvals", {}).get("converged", True))
            ci = result.conf_int()
            known = np.isfinite(np.asarray(result.bse, dtype=float)).all() and np.isfinite(ci).to_numpy().all()
            diagnostic.update(converged=converged, finite_uncertainty=bool(known), fitted_n=int(result.nobs))
            diagnostic["warnings"] = list(dict.fromkeys(str(w.message) for w in captured))
            large_error = bool(np.max(np.abs(result.bse)) > 50) if known else False
            diagnostic["potential_separation_or_instability"] = large_error
            ok = converged and known and not large_error and not any(
                "separation" in msg.lower() or "failed to converge" in msg.lower() for msg in diagnostic["warnings"]
            )
            diagnostic["status"] = "estimable" if ok else "unstable"
            if ok:
                ci.columns = ["ci_95_low", "ci_95_high"]
                ci.join(result.params.rename("coefficient")).join(result.pvalues.rename("p")).to_csv(output / f"{name}.csv")
            summary_text = result.summary().as_text()
    except (ValueError, np.linalg.LinAlgError, RuntimeError, ZeroDivisionError) as error:
        diagnostic.update(status="not estimable", error=f"{type(error).__name__}: {error}")
    if diagnostic["status"] != "estimable" and name.endswith("_logit"):
        try:
            diagnostic["supplemental_fit"] = bias_reduced_logistic(output, name, usable, outcome, predictors)
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as error:
            diagnostic["supplemental_fit"] = {"status": "not estimable", "error": str(error)}
            reduced, kept, pooling = pool_sparse_predictors(usable, predictors)
            try:
                diagnostic["reduced_exploratory_fit"] = {
                    **bias_reduced_logistic(output, name + "_pooled", reduced, outcome, kept),
                    "predictors": kept, "pooled_levels": pooling,
                }
            except (ValueError, np.linalg.LinAlgError, RuntimeError) as reduced_error:
                diagnostic["reduced_exploratory_fit"] = {"status": "not estimable", "error": str(reduced_error),
                                                         "predictors": kept, "pooled_levels": pooling}
    if diagnostic["status"] != "estimable" and name.endswith("_ordinal"):
        reduced, kept, pooling = pool_sparse_predictors(usable, predictors)
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                alt = fit(reduced, outcome, model_args[0], kept)
            finite = np.isfinite(np.asarray(alt.bse)).all()
            ok = bool(alt.mle_retvals.get("converged", False) and finite and np.max(alt.bse) < 50)
            diagnostic["reduced_exploratory_fit"] = {
                "status": "estimable" if ok else "unstable", "predictors": kept,
                "pooled_levels": pooling, "n": int(alt.nobs),
                "warnings": [str(w.message) for w in captured],
            }
            if ok:
                limits = alt.conf_int()
                limits.columns = ["ci_95_low", "ci_95_high"]
                limits.join(alt.params.rename("coefficient")).join(alt.pvalues.rename("p")).to_csv(
                    output / f"{name}_pooled.csv")
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as error:
            diagnostic["reduced_exploratory_fit"] = {"status": "not estimable", "error": str(error),
                                                     "predictors": kept, "pooled_levels": pooling}
    (output / f"{name}.json").write_text(json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8")
    if summary_text:
        prefix = "UNSTABLE MODEL DIAGNOSTIC. DO NOT USE FOR INFERENCE.\n\n" if diagnostic["status"] != "estimable" else ""
        (output / f"{name}.txt").write_text(prefix + summary_text + "\n", encoding="utf-8")
    print(json.dumps(diagnostic))
    return diagnostic


def pool_sparse_predictors(data, predictors, minimum_n=20):
    """For a failed fit, merge sparse categories using counts independent of outcomes."""
    reduced = data.copy()
    pooling = {}
    for col in predictors:
        if not pd.api.types.is_numeric_dtype(reduced[col]):
            counts = reduced[col].value_counts()
            rare = sorted(counts[counts < minimum_n].index)
            if rare:
                reduced[col] = reduced[col].where(~reduced[col].isin(rare), "Other (pooled)")
                pooling[col] = rare
    kept = [col for col in predictors if reduced[col].nunique() > 1]
    return reduced, kept, pooling
