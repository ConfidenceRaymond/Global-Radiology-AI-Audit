"""Refit the four rare-event models on the analysis sample."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.stats import chi2
from statsmodels.miscmodels.ordinal_model import OrderedModel

from .reviewed_input import SID, training_demographics_flag


TRAINING = "P1_training_demographics"
MULTISITE = "P3_multisite"
PCCP = "P6_PCCP"
GET_BANDS = "P7_J4_GET"
GET_LEVELS = ["Low transparency", "Moderate transparency", "High transparency"]


def _optimize(objective, start):
    fit = minimize(objective, start, method="BFGS", jac=True,
                   options={"gtol": 1e-7, "maxiter": 1500})
    gradient = np.linalg.norm(objective(fit.x)[1], ord=np.inf)
    if not np.isfinite(fit.fun) or not np.isfinite(gradient) or gradient > 2e-4:
        raise RuntimeError(f"Penalized fit did not converge. Max absolute score {gradient:g}.")
    return fit, gradient


def fit_firth(data, formula, terms, name):
    """Return adjusted odds ratios with profile penalized-likelihood intervals."""
    model = smf.logit(formula, data)
    x, y = model.exog, model.endog
    if np.linalg.matrix_rank(x) != x.shape[1] or set(y) != {0, 1}:
        raise ValueError(f"{name}: rank or outcome support insufficient")

    def components(beta):
        eta = x @ beta
        probability = expit(eta)
        variance = probability * expit(-eta)
        info = (x.T * variance) @ x
        return eta, probability, variance, info

    def objective(beta):
        eta, probability, variance, info = components(beta)
        factor = cho_factor(info)
        half_logdet = np.log(np.diag(factor[0])).sum()
        leverage = variance * np.einsum("ij,ji->i", x, cho_solve(factor, x.T))
        penalized_ll = np.dot(y, eta) - np.logaddexp(0, eta).sum() + half_logdet
        score = x.T @ (y - probability + leverage * (.5 - probability))
        return -penalized_ll, -score

    optimum, gradient = _optimize(objective, np.zeros(x.shape[1]))
    info = components(optimum.x)[-1]
    result = []
    for term in terms:
        j = model.exog_names.index(term)
        free = np.arange(x.shape[1]) != j
        estimate = optimum.x[j]

        def profile(value):
            def fixed(nuisance):
                beta = optimum.x.copy()
                beta[j], beta[free] = value, nuisance
                loss, adjustment = objective(beta)
                return loss, adjustment[free]
            fit, _ = _optimize(fixed, optimum.x[free])
            return max(0., 2 * (fit.fun - optimum.fun))

        assert profile(estimate) < 1e-7
        cutoff = chi2.ppf(.95, 1)
        bounds = []
        for direction in (-1, 1):
            distance = max(np.sqrt(np.linalg.inv(info)[j, j]) * 2, .05)
            for _ in range(14):
                endpoint = estimate + direction * distance
                if profile(endpoint) >= cutoff:
                    break
                distance *= 1.6
            else:
                raise RuntimeError(f"{name}: unable to bracket {term}'s profile interval")
            bounds.append(brentq(lambda value: profile(value) - cutoff,
                                 *sorted([estimate, endpoint]), xtol=1e-8))
        result.append({
            "model": name, "outcome": model.endog_names, "term": term,
            "n": len(y), "events": int(y.sum()), "parameters": x.shape[1],
            "odds_ratio": np.exp(estimate), "ci_low": np.exp(bounds[0]),
            "ci_high": np.exp(bounds[1]), "p": chi2.sf(profile(0), 1),
            "method": "Firth with profile penalized-likelihood 95% CI",
            "max_abs_adjusted_score": gradient, "formula": formula,
        })
    estimates = pd.Series(optimum.x, index=model.exog_names, name="coefficient")
    return result, estimates


def _pool(frame, reference, columns, minimum=20):
    result = frame.copy()
    mapping = []
    for column in columns:
        counts = reference[column].value_counts()
        rare = counts.index[counts.lt(minimum)]
        result[column] = result[column].where(~result[column].isin(rare), "Other (pooled)")
        mapping.extend({"column": column, "label": value, "reference_n": int(counts[value]),
                        "used_as": "Other (pooled)" if value in rare else value}
                       for value in counts.index)
    return result, mapping


def _band_models(frame, reference):
    predictors = ["Pathway", "Primary_Modality"]
    data, pooling = _pool(frame, reference, predictors)
    data["J4_GET_Band"] = pd.Categorical(data["J4_GET_Band"], GET_LEVELS, ordered=True)
    data = data.dropna(subset=["J4_GET_Band", "Year", *predictors])
    formula = "Year + C(Pathway) + C(Primary_Modality)"
    above = data.assign(Response=data["J4_GET_Band"].ne("Low transparency").astype(int),
                        Threshold="above_high")
    low = data.assign(Response=data["J4_GET_Band"].eq("High transparency").astype(int),
                      Threshold="low_only")
    zero_event_levels = {
        column: sorted(str(level) for level, group in low.groupby(column)
                       if group["Response"].sum() in (0, len(group)))
        for column in predictors
    }
    diagnostic = {
        "upper_threshold_zero_event_levels": zero_event_levels,
        "proportional_odds_global_p": None,
        "common_odds_reportable": False,
        "interpretation": "Threshold-specific penalized fits were retained. The unpenalized proportionality diagnostic can separate in zero-event strata.",
    }

    estimates = []
    coefficients = {}
    for label, view in (("above_high", above), ("low_only", low)):
        result, params = fit_firth(view, f"Response ~ {formula}", ["Year"], f"{GET_BANDS}_{label}")
        estimates.extend(result)
        coefficients[label] = params

    with warnings.catch_warnings(record=True) as ordinal_warnings:
        warnings.simplefilter("always")
        ordinal = OrderedModel.from_formula(
            f"J4_GET_Band ~ {formula}", data, distr="logit"
        ).fit(method="bfgs", maxiter=1500, disp=False)
    ordinal_fit_ok = (ordinal.mle_retvals["converged"] and np.isfinite(ordinal.bse).all()
                      and not ordinal_warnings)
    diagnostic["ordinal_converged"] = bool(ordinal_fit_ok)
    if ordinal_fit_ok:
        beta = float(ordinal.params["Year"])
        limits = ordinal.conf_int().loc["Year"].to_numpy()
        estimates.append({
            "model": f"{GET_BANDS}_common_odds", "term": "Year", "outcome": "Ordered GET band",
            "n": len(data), "events": None, "parameters": len(ordinal.params),
            "odds_ratio": np.exp(beta), "ci_low": np.exp(limits[0]), "ci_high": np.exp(limits[1]),
            "p": float(ordinal.pvalues["Year"]), "formula": formula,
            "method": "Pooled proportional odds, Wald 95% CI; diagnostic only",
        })
        coefficients["common_odds"] = ordinal.params.rename("coefficient")
    return estimates, coefficients, pooling, diagnostic


def model_inputs(frame):
    data = frame.copy()
    data["Year"] = data["Published_Year"] - 2020
    data["Any_Demo_Reported"] = training_demographics_flag(data["C2a-Training_Demographics_Reported"], data[SID]).astype(int)
    modalities = ["CT", "MRI", "Ultrasound", "X-ray", "Mammography", "PET/CT"]
    data["Modality_Clean"] = data["Primary_Modality"].where(data["Primary_Modality"].isin(modalities), "Other")
    data["Body_Region_Clean"] = data["Primary_Body_Region"].replace(
        {"Head/neck": "Other", "Ophthalmology": "Other", "Body": "Other"}
    )
    return data


def correct_model(frame, primary, name, output):
    """Save focused contrasts, fit diagnostics and coefficients for one model."""
    import json

    data = model_inputs(frame)
    pooling, diagnostic = [], {}
    if name == TRAINING:
        data, pooling = _pool(data, model_inputs(primary), ["Modality_Clean", "Body_Region_Clean"])
        estimates, params = fit_firth(data, "Any_Demo_Reported ~ Year + C(Modality_Clean) + C(Body_Region_Clean)", ["Year"], name)
        coefficients = {"fit": params}
    elif name == MULTISITE:
        predictors = ["Pathway", "Primary_Modality", "Primary_Body_Region"]
        data = data.dropna(subset=["Multi_Site_Flag", "Year", *predictors])
        reference = primary.dropna(subset=["Multi_Site_Flag", "Published_Year", *predictors])
        original_design = smf.logit(
            "Multi_Site_Flag ~ Year + C(Pathway) + C(Primary_Modality) + C(Primary_Body_Region)", data
        ).exog
        diagnostic = {"original_rank": int(np.linalg.matrix_rank(original_design)),
                      "original_parameters": original_design.shape[1]}
        data, pooling = _pool(data, reference, predictors)
        estimates, params = fit_firth(data, "Multi_Site_Flag ~ Year + C(Pathway) + C(Primary_Modality) + C(Primary_Body_Region)", ["Year"], name)
        coefficients = {"fit": params}
    elif name == PCCP:
        terms = ["Year", "J4_Composite_Score"]
        predictors = ["Pathway", "Primary_Modality"]
        complete = data.dropna(subset=["Has_PCCP", "Year", "J4_Composite_Score", *predictors])
        formula = "Has_PCCP ~ Year + C(Pathway) + C(Primary_Modality) + J4_Composite_Score"
        original_design = smf.logit(formula, complete).exog
        diagnostic = {"original_rank": int(np.linalg.matrix_rank(original_design)),
                      "original_parameters": original_design.shape[1]}
        pooled, pooling = _pool(complete, complete, predictors)
        estimates, params = fit_firth(pooled, formula, terms, name)
        recent, alt = fit_firth(data.loc[data["Published_Year"].between(2023, 2026)],
                               "Has_PCCP ~ Year + J4_Composite_Score", terms, f"{name}_2023_2026")
        estimates.extend(recent)
        coefficients = {"fit": params, "2023_2026": alt}
        diagnostic["recent_window"] = "Exploratory 2023–2026 model with year and composite only."
    elif name == GET_BANDS:
        estimates, coefficients, pooling, diagnostic = _band_models(data, primary)
    else:
        raise ValueError(f"Unknown correction {name}")

    output.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(estimates)
    tab.to_csv(output / f"{name}_corrected.csv", index=False)
    pd.concat(coefficients, names=["fit", "term"]).to_csv(output / f"{name}_coefficients.csv")
    if pooling:
        pd.DataFrame(pooling).to_csv(output / f"{name}_pooling.csv", index=False)
    (output / f"{name}_diagnostic.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
    return tab
