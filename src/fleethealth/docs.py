"""Generated blocks of the READMEs, the model cards and the portfolio case page.

Every figure comes from data/app/metrics.json (built from reports/*.json); blocks sit between
`<!-- results:NAME:start -->` and `<!-- results:NAME:end -->` markers and are replaced in place.

    python -m fleethealth.docs [--site PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

from fleethealth import guide
from fleethealth.config import APP_DATA, REPORTS, ROOT
from fleethealth.fmt import num, pct

log = logging.getLogger(__name__)

ORDER = ("cox", "rsf", "logistic", "xgboost_aft", "lightgbm", "weibull")
LABEL = {
    "en": {
        "cox": "Landmark Cox PH (chosen on validation)",
        "rsf": "Random Survival Forest",
        "logistic": "Baseline: logistic regression on the last readout",
        "xgboost_aft": "XGBoost survival:aft",
        "lightgbm": "LightGBM multiclass",
        "weibull": "Baseline: fleet Weibull (age only)",
    },
    "es": {
        "cox": "Cox de riesgos proporcionales (elegido en validación)",
        "rsf": "Random Survival Forest",
        "logistic": "Baseline: logística sobre la última lectura",
        "xgboost_aft": "XGBoost survival:aft",
        "lightgbm": "LightGBM multiclase",
        "weibull": "Baseline: Weibull de flota (solo edad)",
    },
}


def load(app_dir: Path = APP_DATA) -> dict:
    return json.loads((app_dir / "metrics.json").read_text(encoding="utf-8"))


def tldr(m: dict, lang: str) -> str:
    t, never = m["test"], m["reference_test"]["always_0"]
    cox, logit = t["cox"]["challenge_cost"], t["logistic"]["challenge_cost"]
    bayes = m["decision"]["rules"]["test"]["bayes"]
    best_lit = min(d["test_cost"] for d in m["literature"])
    w, fleet = m["weibull"], m["decision"]["test_vehicles"]
    if lang == "es":
        return "\n".join(
            [
                f"- **Dolor:** una falla del componente en ruta cuesta entre 200 y 500 unidades del "
                f"desafío de Scania, contra 7 a 10 de una revisión innecesaria; revisar por edad no "
                f"ayuda (Weibull de la flota: {num(t['weibull']['challenge_cost'])}, más que no "
                f"revisar: {num(never)}).",
                f"- **Modelo:** Cox de riesgos proporcionales sobre variables de sensores hasta el "
                f"punto de corte, elegido en validación y probado una vez en {num(m['decision']['test_vehicles'])} "
                f"camiones nunca vistos: costo **{num(cox)}** ({pct((never - cox) / never)} menos "
                f"que no revisar; baseline logística {num(logit)}). El mejor resultado publicado en "
                f"el mismo conjunto es {num(best_lit)}. El componente se desgasta (Weibull β = "
                f"{num(w['beta'], decimals=2)}).",
                f"- **Decisión:** revisar cuando el costo esperado de no hacerlo supera al de la "
                f"revisión: el {pct(bayes['inspections'] / fleet)} de la flota "
                f"({num(bayes['inspections'])} de {num(fleet)} camiones), "
                f"{num(bayes['failures_caught'])} de {num(bayes['failures'])} fallas detectadas; si "
                f"el taller no da abasto, revisar a los de mayor riesgo hasta su capacidad (en la "
                f"app, como % de la flota y revisiones al día).",
            ]
        )
    return "\n".join(
        [
            f"- **Pain:** a failure of the component on the road costs 200 to 500 units of Scania's "
            f"challenge, against 7 to 10 for an unnecessary check; inspecting by age does not help "
            f"(fleet Weibull: {num(t['weibull']['challenge_cost'], 'en')}, more than never "
            f"inspecting: {num(never, 'en')}).",
            f"- **Model:** a landmark Cox model on sensor features up to the cut point, chosen on "
            f"validation and tested once on {num(m['decision']['test_vehicles'], 'en')} unseen "
            f"vehicles: cost **{num(cox, 'en')}** ({pct((never - cox) / never, 'en')} below never "
            f"inspecting; logistic baseline {num(logit, 'en')}). The best published result on the "
            f"same test set is {num(best_lit, 'en')}. The component wears out (Weibull beta = "
            f"{num(w['beta'], 'en', decimals=2)}).",
            f"- **Decision:** inspect when the expected cost of not inspecting exceeds the cost of "
            f"the check: {pct(bayes['inspections'] / fleet, 'en')} of the fleet "
            f"({num(bayes['inspections'], 'en')} of {num(fleet, 'en')} vehicles), "
            f"{num(bayes['failures_caught'], 'en')} of {num(bayes['failures'], 'en')} failures "
            f"caught; if the workshop cannot cope, inspect the riskiest up to its capacity (in the "
            f"app, as a share of the fleet and checks a day).",
        ]
    )


def plain(m: dict, lang: str) -> str:
    if lang == "es":
        return guide.why(m)
    t, never = m["test"], m["reference_test"]["always_0"]
    cox = t["cox"]["challenge_cost"]
    bayes = m["decision"]["rules"]["test"]["bayes"]
    best_lit = min(d["test_cost"] for d in m["literature"])
    return (
        "**The problem.** If the component fails on the road, the truck stops and the transport "
        "has to be replanned: in Scania's challenge that costs 200 to 500 units, against 7 to 10 "
        "for a check that turns out unnecessary. Calendar maintenance replaces healthy parts or "
        "comes too late.\n\n"
        "**The usual method** is to inspect by age or mileage, or not at all until something "
        "fails.\n\n"
        "**What FleetHealth does.** From each truck's sensor readouts it estimates the "
        "probability that the component fails within the next 6, 12, 24 or 48 time units, and "
        "recommends a check when the expected cost of skipping it exceeds the cost of the check.\n\n"
        f"**Result on {num(m['decision']['test_vehicles'], 'en')} trucks the model never saw.** "
        f"The total cost falls from {num(never, 'en')} (never inspect) to **{num(cox, 'en')}** "
        f"({pct((never - cox) / never, 'en')} less), inspecting {num(bayes['inspections'], 'en')} "
        f"trucks and catching {num(bayes['failures_caught'], 'en')} of "
        f"{num(bayes['failures'], 'en')} failures. Inspecting by age alone costs "
        f"{num(t['weibull']['challenge_cost'], 'en')}, more than never inspecting. The best "
        f"published result on the same test set and cost table is {num(best_lit, 'en')}."
    )


def results(m: dict, lang: str, level: str = "###") -> str:
    es = lang == "es"
    lines = [
        f"{level} {'Prueba: 5.045 camiones nunca vistos' if es else 'Test: 5,045 unseen vehicles'}",
        "",
        (
            "Costo del desafío IDA 2024 (menor es mejor); cada camión recibe la decisión de menor "
            "costo esperado con probabilidades calibradas en validación; prueba evaluada una vez."
            if es
            else "IDA 2024 challenge cost (lower is better); each vehicle gets the decision with "
            "the lowest expected cost from probabilities calibrated on validation; test scored "
            "once."
        ),
        "",
        (
            "| Modelo | Costo en prueba | Inspecciones | AUC falla próxima | C de Uno (CV) |"
            if es
            else "| Model | Test cost | Inspections | AUC imminent | Uno's C (CV) |"
        ),
        "|---|--:|--:|--:|--:|",
    ]
    for k in ORDER:
        r, cv = m["test"][k], m["cv"][k]
        cost = num(r["challenge_cost"], lang)
        cost = f"**{cost}**" if k == "cox" else cost
        lines.append(
            f"| {LABEL[lang][k]} | {cost} | {num(r['alarms'], lang)} | "
            f"{num(r['auc_imminent'], lang, decimals=3)} | {num(cv['uno_c'], lang, decimals=3)} |"
        )
    never = m["reference_test"]["always_0"]
    lines.append(
        f"| {'Nunca inspeccionar' if es else 'Never inspect'} | {num(never, lang)} | 0 | — | — |"
    )
    lines += [
        "",
        (
            "Resultados publicados en el mismo conjunto de prueba y con la misma tabla de costos "
            f"([Dimidov et al., 2026]({m['literature_url']}); no recalculados aquí, protocolos no "
            "idénticos):"
            if es
            else "Published results on the same test set and cost table "
            f"([Dimidov et al., 2026]({m['literature_url']}); not recomputed here, protocols not "
            "identical):"
        ),
        "",
    ]
    for d in m["literature"]:
        name = d["label_es"] if es else d["source"]
        lines.append(f"- {name}: {num(d['test_cost'], lang)}.")
    return "\n".join(lines)


def key_result(m: dict, lang: str) -> str:
    t, never = m["test"], m["reference_test"]["always_0"]
    cox = t["cox"]["challenge_cost"]
    if lang == "es":
        return (
            f"Costo de mantenimiento {pct((never - cox) / never)} menor que no revisar en 5.045 "
            f"camiones nunca vistos ({num(cox)} frente a {num(never)}), al nivel del mejor "
            "resultado publicado"
        )
    return (
        f"Maintenance cost {pct((never - cox) / never, 'en')} below never inspecting on 5,045 "
        f"unseen trucks ({num(cox, 'en')} vs {num(never, 'en')}), on par with the best published "
        "result"
    )


def inject(text: str, name: str, content: str) -> str:
    start, end = f"<!-- results:{name}:start -->", f"<!-- results:{name}:end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if len(pattern.findall(text)) != 1:
        raise ValueError(f"expected one '{name}' results block")
    return pattern.sub(lambda _: f"{start}\n{content}\n{end}", text)


def refresh(path: Path, m: dict, lang: str, level: str = "###") -> bool:
    text = path.read_text(encoding="utf-8")
    if "<!-- results:" not in text:
        return False
    for name, make in (("tldr", tldr), ("plain", plain), ("key", key_result)):
        if f"results:{name}:" in text:
            text = inject(text, name, make(m, lang))
    if "results:tables:" in text:
        text = inject(text, "tables", results(m, lang, level))
    path.write_text(text, encoding="utf-8", newline="\n")
    return True


def run(root: Path = ROOT, reports_dir: Path = REPORTS, app_dir: Path = APP_DATA) -> None:
    m = load(app_dir)
    (reports_dir / "key_result.json").write_text(
        json.dumps(
            {lang: key_result(m, lang) for lang in ("en", "es")}, ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for path, lang in (
        (root / "README.md", "en"),
        (root / "README.es.md", "es"),
        (reports_dir / "model_card.md", "en"),
        (reports_dir / "model_card.es.md", "es"),
    ):
        if path.exists() and refresh(path, m, lang):
            log.info("refreshed %s", path.name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", type=Path, help="portfolio case page to fill (Spanish)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.site:
        refresh(args.site, load(), "es")
        log.info("filled %s", args.site)
    else:
        run()


if __name__ == "__main__":
    main()
