"""Builds report.pdf from reports/results.json and reports/figures/*.png.

Run after the notebook:  .venv/Scripts/python tools/build_report.py
"""
import json
import pathlib
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
R = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf8"))

# Arial has the shekel sign and the maths symbols used below.
FONTS = pathlib.Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Body", str(FONTS / "arial.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(FONTS / "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("Body-Italic", str(FONTS / "ariali.ttf")))
pdfmetrics.registerFont(TTFont("Body-BoldItalic", str(FONTS / "arialbi.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONTS / "consola.ttf")))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402
registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic")

INK, INK2, RULE, BAND = colors.HexColor("#191919"), colors.HexColor("#555555"), colors.HexColor("#c2c2c2"), colors.HexColor("#f1f5fb")
ACCENT = colors.HexColor("#1b64be")
body = ParagraphStyle("body", fontName="Body", fontSize=9.2, leading=12.4, textColor=INK, spaceAfter=4)
small = ParagraphStyle("small", parent=body, fontSize=7.8, leading=9.8, spaceAfter=0)
cap = ParagraphStyle("cap", parent=body, fontSize=8, leading=10, textColor=INK2, alignment=TA_CENTER, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=body, fontName="Body-Bold", fontSize=13, leading=16, textColor=ACCENT, spaceBefore=8, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=body, fontName="Body-Bold", fontSize=10.2, leading=13, spaceBefore=5, spaceAfter=2)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=11, bulletIndent=2, spaceAfter=2)
title = ParagraphStyle("title", parent=body, fontName="Body-Bold", fontSize=18, leading=22, alignment=TA_CENTER, spaceAfter=4)
subtitle = ParagraphStyle("subtitle", parent=body, fontSize=10.5, leading=14, alignment=TA_CENTER, textColor=INK2)


def fmt(text, mono=8.4):
    """Tiny markdown: **bold**, *italic*, `code`."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"`(.+?)`", rf'<font face="Mono" size="{mono}">\1</font>', text)
    return text


story = []
P = lambda t, s=body: story.append(Paragraph(fmt(t), s))  # noqa: E731
H1 = lambda t: story.append(Paragraph(fmt(t), h1))  # noqa: E731
H2 = lambda t: story.append(Paragraph(fmt(t), h2))  # noqa: E731


def B(*items):
    for t in items:
        story.append(Paragraph(fmt(t), bullet, bulletText="•"))


def fig(name, width_cm, caption):
    img = Image(str(FIG / name))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_cm * cm, width_cm * cm * ratio
    story.append(KeepTogether([img, Paragraph(fmt(caption), cap)]))


def table(rows, widths, header=True, size=7.8, zebra=True):
    st = ParagraphStyle("t", parent=small, fontSize=size, leading=size + 2)
    sth = ParagraphStyle("th", parent=st, fontName="Body-Bold")
    data = [[Paragraph(fmt(str(c), mono=size - 0.6), sth if (header and i == 0) else st) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2),
             ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE), ("TOPPADDING", (0, 0), (-1, -1), 2),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        style += [("BACKGROUND", (0, i), (-1, i), BAND) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 5))


sh = lambda v: f"₪{v:,.0f}"  # noqa: E731
cv = {(r["model"], r["metric"]): r for r in R["cv_summary"]}
rf_name = [m for m, _ in cv if m.startswith("Random Forest")][0]
curve = {r["min_samples_leaf"]: r for r in R["complexity_curve"]}
fair = [r for r in R["fairness"]]
T = R["target"]

# ---------------------------------------------------------------- title
story += [Spacer(1, 4), Paragraph("Predicting Annual Motor-Insurance Claim Cost", title),
          Paragraph("Machine Learning, final project · Elastic Net and Random Forest with 10-fold cross-validation", subtitle),
          Paragraph("Student: [Your name] (individual submission) · December 2026", subtitle), Spacer(1, 8)]

P(f"**Summary.** From 45,000 driver-years I built a model that predicts a new customer's claim cost for the coming year from the "
  f"application form only. The delivered **Elastic Net** reaches a 10-fold CV RMSE of **{sh(cv[('Elastic Net','RMSE')]['mean'])}** "
  f"(linear baseline {sh(cv[('Baseline linear','RMSE')]['mean'])}, predicting the mean {sh(R['const_rmse'])}), better than a **Random Forest** "
  f"({sh(cv[(rf_name,'RMSE')]['mean'])}). The key finding is that claim cost is **multiplicative**, so the linear model works on all pairwise products of the "
  f"features (heavily regularised), not on the raw columns alone. Claim cost is still mostly chance at the individual level (R² ≈ "
  f"{cv[('Elastic Net','R2')]['mean']:.2f}): the model ranks *risk profiles* well but cannot know who will crash this year. Post-period fields are never used, "
  f"and every learned preprocessing step sits inside the CV pipeline.")

# ---------------------------------------------------------------- 1
H1("1. The data and the processed feature set")
P(f"Each row is one driver in one policy year; the target `annual_claim_cost` is **zero-inflated and heavy-tailed**: {T['share_zero']:.1%} of drivers "
  f"cost ₪0, the mean is {sh(T['mean'])}, the 99th percentile {sh(T['q99'])} and the maximum {sh(T['max'])}; {T['share_over_10k']:.1%} cost more than ₪10,000. "
  "Because RMSE squares errors, a few catastrophic years dominate it. The file is deliberately dirty, and every issue is handled in `prepare_data`:")
di = R["data_issues"]
table([["Issue found", "Rows", "Handling"],
       ["Gender in 8 spellings (M, m, Male, female…)", f"{list(di.values())[0]:,}", "trim + lower-case + map to M/F; anything else → missing"],
       ["`vehicle_value` as text with thousands separator (\"22,000\")", f"{list(di.values())[1]:,}", "strip commas, parse as number"],
       ["`annual_km_estimated` = 999999 placeholder / empty", f"{list(di.values())[2]:,} / {list(di.values())[3]:,}", "both → missing + `km_missing` flag"],
       ["`prior_claims_5y` empty (new drivers, partial registries)", f"{list(di.values())[4]:,}", "median imputation + `prior_claims_missing` flag"],
       ["`has_telematics` = 2 (defined 0/1)", f"{list(di.values())[5]:,}", "clip to 1 (a device is present)"],
       ["`license_years` > age − 16 (impossible)", f"{list(di.values())[6]:,}", "cap at age − 16"]],
      [7.2, 2.2, 8.0])
P("The processed data has **38 columns**: 22 cleaned raw fields (15 numeric, 7 categorical: driver, vehicle, usage, geography) plus "
  "**16 engineered features** (more than the 5 required; most are numeric ratios, interactions or bins):")
table([["Feature", "Formula", "Motivation"]] + [[f"`{r['feature']}`", r["formula"], r["motivation"]] for r in R["feature_table"]],
      [3.2, 5.4, 8.8], size=7.3)

# ---------------------------------------------------------------- 2
H1("2. Exploration for management")
H2("2.1 One-variable linear model: cost by driver age")
a = R["age_lr"]
fig("age_trend.png", 14.5, "Figure 1. Straight-line trend of expected annual cost by age (ages 0-100), over the observed average per age.")
P(f"**Message to the manager:** *\"Each extra year of age lowers the expected annual claim cost by about {sh(abs(a['slope']))}: from "
  f"{sh(a['pred_18'])} at 18 to {sh(a['pred_90'])} at 90. But the line explains less than 1% of the differences between drivers "
  f"(R² = {a['r2']:.3f}). The real pattern is a U-shape: drivers under 25 cost about ₪5,800, almost double, and costs rise again after 75. "
  f"The dashed parts (below 18, above 90) are pure extrapolation; the {sh(a['pred_0'])} at age 0 means nothing.\"* "
  "The headline \"younger costs more\" is right, but age has to enter the real model non-linearly.")
H2("2.2 Strategy by age group")
P("A driver is *expensive* above ₪10,000 (9.2% overall). Assuming, as instructed, a normal cost distribution within each age group, "
  "P(cost > 10,000) = 1 − Φ((10,000 − μ)/σ):")
rows = [["Age", "Drivers", "Mean cost", "σ", "Observed > ₪10k", "Normal P(> ₪10k)", "vs avg"]]
for d in R["decades"]:
    rows.append([d["decade"], f"{d['drivers']:,}", sh(d["mean_cost"]), sh(d["std_cost"]), f"{d['observed_share_over_10k']:.1%}",
                 f"{d['normal_P_over_10k']:.1%}", f"{d['risk_vs_average']:.2f}×"])
table(rows, [1.8, 1.8, 2.2, 2.2, 2.9, 3.0, 1.6])
B("**18-24 (1.83× risk): insure, but price the risk.** Young-driver surcharge, **mandatory telematics** with a discount for good scores, high deductible; "
  f"decline or heavily load sports cars and pickups (the Elastic Net expects {sh(R['enet_age_effect_sports']['18'])} for an 18-year-old in a sports car vs "
  f"{sh(R['enet_age_effect_small']['18'])} in a small car).",
  "**25-29 (1.26×): transitional.** Moderate loading that falls automatically with each claim-free year, to keep them as they join the core book.",
  "**30-59 (0.88-1.0×): core book.** Standard pricing; compete on price for growth; loyalty and multi-car discounts.",
  "**60-79 (0.73-0.76×): most profitable.** Lowest risk, so market to them actively with discounts and partner channels.",
  "**80+ (1.14×): risk rises again.** Accept with a modest loading, annual renewal, and encourage vision/medical checks and telematics.")
P("**About the normal assumption:** it gives about **double** the observed probability in every group (36.6% vs 16.9% for 18-24). With σ > μ a normal "
  "curve puts mass on negative costs and on mid-range costs, while the real data is 65% exact zeros plus a long tail. The *ranking* of groups, and so the "
  "strategy, is unchanged, but management should be shown the observed shares, not the normal-model probabilities.")

# ---------------------------------------------------------------- 3
H1("3. `prepare_data(df)`")
P("`prepare_data` takes a raw `dataset.csv`-shaped DataFrame and returns the 38 feature columns. It is defined in the notebook (`%%writefile src/prepare.py`) "
  "and imported from the same file at test time. Its design rules:")
B("**Deterministic and row-independent:** it learns *nothing* from the data it receives (no means, no category lists fitted on the file). The output for a "
  "row does not depend on the other rows, which the notebook checks (1 row = 500 rows = full file). Because it learns nothing, it also cannot leak.",
  "**Steps:** (1) create any missing input column as all-missing; (2) parse numbers (\"22,000\" → 22000) and clean impossible values (999999 km → missing, "
  "telematics 2 → 1, licence ≤ age − 16, percentages to 0-100, negatives to 0) and cap every numeric field to the range seen in training (e.g. vehicle value ₪3k-700k), "
  "because the Elastic Net multiplies features in pairs and would extrapolate an absurd input quadratically; (3) normalise categories (trim, lower-case, gender spellings); "
  "(4) build the 16 engineered features; (5) return the fixed column list. Leakage columns and identifiers are never returned.",
  "**Missing values:** numeric NaNs are left for the pipeline, which fills them with the **training-fold median** and adds a 0/1 *missing-indicator*, because "
  "missingness predicts cost (drivers who do not report mileage cost ₪5,164 vs ₪2,745). Missing categories become the level `missing`. *Why:* median "
  "imputation is robust to the skewed fields, and the indicator keeps the information that the value was absent.",
  "**Unseen input:** a category outside the known vocabulary (e.g. country `CN`, vehicle `truck`) becomes `other`, and `OneHotEncoder(handle_unknown="
  "\"ignore\")` encodes any level not seen in training as all-zeros, so the prediction falls back to the average category instead of crashing. Rare levels "
  "(fewer than 20 rows) are grouped by `min_frequency=20`. *Why:* the graders' file may contain values we never saw; a sensible average prediction beats an error.")
P("The notebook tests a single row, a 500-row batch, and deliberately broken rows (unknown country and vehicle, \" FEMALE \", empty value, \"1,250,000\", "
  "999999 km, missing age, and a whole column dropped). All of them run through `prepare_data → model.predict` and give finite predictions.")

# ---------------------------------------------------------------- 4
H1("4. Model comparison")
P("Both models are `Pipeline`(`ColumnTransformer`[median imputer + missing-indicators + `StandardScaler` for numbers; constant imputer + `OneHotEncoder` for "
  "categories] → model). **Elastic Net:** after that block, `PolynomialFeatures(2, interaction_only=True)` adds every pairwise product of the "
  f"{R['final_enet']['n_inputs_before_pairs']} columns (products of two levels of the same category are always 0 and are dropped), the result is standardised, and "
  "`ElasticNetCV` tunes α (20 values) and `l1_ratio` ∈ {0.5, 0.75, 0.9, 1.0} by an inner 3-fold CV that only sees the outer training fold (nested CV). "
  "It chose **l1_ratio = 0.9 with α ≈ 9-13 in 9 of 10 folds** (one fold: Lasso, α = 50), so the choice is stable; the final "
  f"model keeps {R['final_enet']['n_nonzero']:,} of {R['final_enet']['n_features']:,} columns. **Random Forest:** 300 trees, `max_features=0.33`, "
  f"`min_samples_leaf={R['best_leaf']}` (section 4.2). All models use the same `KFold(10, shuffle=True, random_state=42)` folds.")
mr = R["multiplicative"]["ratio"]
P("**Why pairwise products?** Average cost by prior claims, relative to 0-claim drivers of the same country, is about the same *ratio* everywhere "
  f"(3 prior claims: ×{mr['US']['3.0']} in the US, ×{mr['BR']['3.0']} in Brazil, ×{mr['DE']['3.0']} in Germany), so in ₪ a prior claim is worth ~4× more in the US. "
  "Cost is *frequency × severity*, i.e. multiplicative, and an additive model has one slope per feature. Products such as `prior_claims_5y × country_US` let a "
  f"linear model bend each slope per segment; they are worth {sh(cv[('Additive Elastic Net (no interactions)','RMSE')]['mean'] - cv[('Elastic Net','RMSE')]['mean'])} of RMSE "
  "(row \"additive\" below). Strong regularisation keeps the 2,309 columns from overfitting.")
rows = [["Model", "RMSE mean ± sd", "RMSE median", "MAE mean ± sd", "MAE median", "R² mean ± sd", "R² median"]]
for m in ["Constant (mean)", "Baseline linear", "Additive Elastic Net (no interactions)", "Elastic Net", rf_name]:
    r1, r2, r3 = cv[(m, "RMSE")], cv[(m, "MAE")], cv[(m, "R2")]
    rows.append([m, f"{sh(r1['mean'])} ± {r1['std']:,.0f}", sh(r1["median"]), f"{sh(r2['mean'])} ± {r2['std']:,.0f}", sh(r2["median"]),
                 f"{r3['mean']:.3f} ± {r3['std']:.3f}", f"{r3['median']:.3f}"])
table(rows, [3.7, 2.6, 1.9, 2.5, 1.9, 2.3, 1.7], size=7.6)
P("**Central measures.** **RMSE → median across folds:** fold RMSE depends on which fold receives the few ₪100k+ claims (Elastic Net range ₪5,868-₪6,852), and "
  "the median is not moved by the single fold that got the ₪224,808 driver. The close mean and median confirm no fold distorts the picture. "
  "**MAE → mean:** MAE is already robust to extreme claims, and its fold values are tight (sd ≈ ₪82) and symmetric, so the mean is the efficient summary. "
  "**R² → median,** for the same reason as RMSE, since each fold's R² is relative to that fold's outlier-driven variance.")
fig("fold_scores.png", 15.5, "Figure 2. Per-fold scores; grey lines join the same fold. The Elastic Net has the lower RMSE in 9 of 10 folds (the tenth is a ₪1 tie).")
H2("4.1 What the Elastic Net says about age (for the manager)")
fig("enet_age_effect.png", 16.5, "Figure 3. Average prediction if every driver were that age (licence capped at age − 16), everything else unchanged. Right: sports-car vs small-car owners.")
eff, effs, effm = R["enet_age_effect"], R["enet_age_effect_sports"], R["enet_age_effect_small"]
am, ai = R["age_coefs_main"], R["age_coefs_inter"]
B("**No single \"age coefficient\":** with pairwise products, age acts mostly *through* other fields. The age main effects are small (75+ band "
  f"+{sh(am['age_band_75+'])}, new driver +{sh(am['new_driver'])} per SD), while the largest age terms are products: *vehicle value × new driver* "
  f"(+{sh(ai['vehicle_value × new_driver'])}), *engine hp × new driver* (+{sh(ai['engine_hp × new_driver'])}), *US × 18-24* (+{sh(ai['country_US × age_band_18-24'])}), "
  f"*engine hp × 18-24* (+{sh(ai['engine_hp × age_band_18-24'])}). Youth and inexperience are expensive **mainly with a powerful or expensive car, and in the US**.",
  f"**Combined effect:** {sh(eff['18'])} if everyone were 18, about {sh(eff['30'])} at 25-30, {sh(eff['60'])} at 60, and back up to {sh(eff['80'])} at 80: "
  "the U-shape the straight line missed.",
  f"**Age matters most for powerful cars:** sports-car owners {sh(effs['18'])} at 18, {sh(effs['60'])} at 60, {sh(effs['80'])} at 80; small-car owners "
  f"{sh(effm['18'])} at 18 and about {sh(effm['40'])} from 30 on. So **price age together with the car**, not as a flat surcharge. "
  "These are associations, not causes: age, licence years and experience share credit, so the combined curves are the reliable summary.")
H2("4.2 Complexity curve: when does the forest start memorising noise?")
fig("complexity_curve.png", 12.5, "Figure 4. Training and 10-fold CV RMSE vs min_samples_leaf (log axis); band = ±1 sd across folds; dashed = constant prediction.")
c1, c5, c20 = curve[1], curve[5], curve[20]
P(f"**(a)** Memorising starts **between leaf = 5 and leaf = 1**. From 500 down to 5 both curves fall, so extra complexity still finds real structure. At leaf = 1 the "
  f"training RMSE keeps collapsing ({sh(c5['train_rmse'])} → {sh(c1['train_rmse'])}) while the CV RMSE turns *up* ({sh(c5['cv_rmse'])} → {sh(c1['cv_rmse'])}). "
  f"Meanwhile the gap explodes ({sh(c20['gap'])} at 20, {sh(c5['gap'])} at 5, {sh(c1['gap'])} at 1). "
  f"**(b)** A fully grown forest fits training rows to {sh(c1['train_rmse'])}, yet no setting gets CV below {sh(c5['cv_rmse'])}, only "
  f"{1 - c5['cv_rmse'] / R['const_rmse']:.0%} better than the constant. So most of the variance in `annual_claim_cost` is **irreducible noise given the form**: "
  "who has an accident this year, and how big it is, is largely chance. The gap is the part of the training fit that is noise. "
  f"**(c)** I chose **leaf = {R['best_leaf']}**, the lowest CV RMSE. Leaf = 1 has the lowest training error *because* it memorises, and training error measures fit to the past, "
  f"not to new customers. Leaf = 20 ({sh(c20['cv_rmse'])}) is statistically tied (within one fold-sd of ≈ ₪380) and would be a defensible, more stable choice. "
  "**(d)** With twice the drivers, each leaf of a given size would be more local and better populated. The CV curve would drop mostly on the complex (left) side, the gap would shrink, "
  "the optimum would move to a *larger* leaf (optimal leaf size grows with n), and the bands would narrow. The constant line and the noise floor would not move.")

# ---------------------------------------------------------------- 5
H1("5. Error analysis and expensive-driver flag")
P("Out-of-fold predictions of the better model (Elastic Net); residual = prediction − actual. Post-period fields appear *only* to diagnose (full list of 20: Appendix B).")
H2("5.1 Five drivers")
B("**#2108 (over by ₪61,832).** 19-year-old French woman, 405 hp sports car worth **₪582,000**, one licence year, no claim. Every product term that charges for youth, "
  "inexperience, power and car value fires at once and a linear model *adds them up*; young drivers in ₪500k+ cars are almost absent from the data, so nothing told it the "
  "effects saturate. The forest, which can only average real neighbours, said ₪20,866.",
  "**#1821 (over by ₪35,502).** 31-year-old US man, professional SUV, 6 prior claims (the maximum), 40% night driving, no mileage reported. Every risk factor "
  "points the same way, but he had no claim. *The model cannot know* the outcome of one year, which is close to a coin-flip even for the riskiest profile (65% of all drivers claim nothing).",
  "**#37523 (under by ₪192,352).** 23-year-old US man, professional pickup, mileage not reported, 4 prior claims; the **most expensive driver in the data** "
  "(₪224,808, 4 at-fault claims). The model ranked him high (₪32,456, 11× average), so the direction was right. *It cannot know* the size of a multi-claim year.",
  "**#596 (under by ₪96,916).** 80-year-old US man, ordinary 138 hp sedan, 63 years licensed, **zero prior claims, zero violations**; predicted ₪5,307 (already above "
  "average for US + 75+), actual ₪102,223 from 3 at-fault claims. Nothing in his form hints at it; a sudden change (health, eyesight) is what a form cannot capture.",
  "**#27457 (under by ₪100,267).** 18-year-old German woman, 486 hp sports car, no licence history; predicted ₪25,467 (8× average), so the risk was seen. But young women "
  "in sports cars in Germany are almost absent from the data, and the female and German terms pull the prediction down.")
H2("5.2 Patterns")
B("**US: 9 of 10 under-predictions** (22% of drivers). The US has the highest severity (₪14.7k per claiming driver vs ₪3-9k elsewhere), so its misses are the largest in ₪. "
  "Over-predictions are more spread out (5 US; FR, DE, IL, GB, IT).",
  "**Sports cars: 8 of 10 over-predictions** (4.1% of drivers), mostly cars worth ₪400-630k. Under-predictions: pickups, SUVs and sports cars (3 each) and one sedan; "
  "**no small cars**. Outliers are young (median 27-30 vs 47), powerful (281-336 hp vs 137), with many prior claims (3-4 vs 1); 16 of 20 are men.",
  "**Over- and under-predicted drivers have the same profile.** Only the *outcome* differs (median claim count 0 vs 3.5). The model finds the risky profile but cannot know which risky drivers will be unlucky. This is the noise floor of section 4.2, seen driver by driver.")
H2("5.3 Comparing the two models")
ov = R["outlier_overlap"]
P(f"**{ov['n_overlap']} of the 20 outliers are shared** ({ov['overlap_under']}/10 under-, {ov['overlap_over']}/10 over-predictions), and on each model's outliers the other model is only "
  "slightly better (₪74-75k vs ₪78-79k mean absolute error), so neither rescues the other's catastrophic misses. The *over*-predictions differ. The **Elastic Net** over-shoots on "
  "**extreme combinations** (young drivers in ₪400-630k sports cars, several countries): its products add up linearly where the data is thin. The **forest**'s worst over-predictions are "
  "**US** drivers (9 of 10) in sports cars or SUVs of ordinary value: 5-driver leaves average a few near-identical neighbours, and one huge claim inflates the leaf. The forest cannot "
  "exceed what its neighbours cost, but it is noisier on common US profiles, which is where the Elastic Net gains most of its advantage.")
H2("5.4 Suggested new features")
B("**Prior claim severity** (₪ of past claims, not just the count): the big under-predictions are multi-claim years, and a count of 3 cannot separate scratches from write-offs.",
  "**Telematics behaviour scores** (harsh braking, speeding, phone use): over- and under-predicted drivers share the same static profile, so only behaviour can separate them.",
  "**Saturating risk terms for rare combinations:** e.g. `min(vehicle_value, ₪250k)` inside the youth and inexperience products, or a smoothed out-of-fold cost for "
  "country × vehicle × age-band cells. This stops the Elastic Net from adding every surcharge for young drivers in luxury cars, and the forest from trusting 5-driver leaves.")
H2("5.5 Flagging expensive drivers (> ₪10,000)")
fr = {(r["model"], r["threshold"]): r for r in R["flag_rules"]}
e6, f6 = fr[("Elastic Net", 6000)], fr[("Random Forest", 6000)]
P(f"**Rule: flag a driver if the predicted cost is above ₪6,000.** On the Elastic Net's out-of-fold predictions it flags {e6['flagged_%']:.1f}% of drivers, with "
  f"**precision {e6['precision']:.1%}** (4× the 9.2% of random flagging) and **recall {e6['recall']:.1%}**. With the forest: precision {f6['precision']:.1%}, "
  f"recall {f6['recall']:.1%}. *Why ₪6,000:* it maximises F1 on the scanned grid, which suits a **review** flag (an underwriter or a telematics requirement "
  f"handles flagged drivers). For automatic **declines**, raise it (₪10k: precision {fr[('Elastic Net', 10000)]['precision']:.0%}, recall "
  f"{fr[('Elastic Net', 10000)]['recall']:.0%}), because a declined good customer is lost revenue. For a telematics requirement, lower it (₪4k: recall "
  f"{fr[('Elastic Net', 4000)]['recall']:.0%}). The threshold was picked from 7 values on the same out-of-fold predictions, so these numbers are very slightly optimistic.")
fig("flag_rule.png", 10.5, "Figure 5. Precision and recall of the flag rule at each threshold.")

# ---------------------------------------------------------------- 6
H1("6. Fairness analysis")
fig("fairness.png", 11.5, "Figure 6. Elastic Net RMSE per slice relative to the overall RMSE (out-of-fold).")
sel = [("gender", "F"), ("gender", "M"), ("age group", "18-24"), ("age group", "25-64"), ("age group", "65+"), ("km reported", "reported"),
       ("km reported", "not reported"), ("country", "US"), ("country", "BR"), ("country", "PL"), ("country", "JP"), ("vehicle type", "sports"),
       ("vehicle type", "motorcycle")]
fd = {(r["model"], r["slice"], r["group"]): r for r in fair}
rows = [["Slice", "n", "Mean cost", "EN RMSE", "EN MAE", "EN RMSE vs all", "EN bias", "RF RMSE", "RF bias"]]
for s, g in sel:
    e, r = fd[("Elastic Net", s, g)], fd[("Random Forest", s, g)]
    rows.append([f"{s}: {g}", f"{e['n']:,}", sh(e["mean_cost"]), sh(e["RMSE"]), sh(e["MAE"]), f"{e['RMSE_vs_overall_%']:+.0f}%",
                 f"{e['bias']:+,.0f}", sh(r["RMSE"]), f"{r['bias']:+,.0f}"])
table(rows, [3.3, 1.4, 1.7, 1.7, 1.6, 2.1, 1.6, 1.7, 1.5], size=7.4)
P("Bias = mean prediction − mean actual (₪). Full table, all countries and vehicle types: Appendix C.", cap)
ga = R["gender_ablation"]
B("**Less accurate slices** (RMSE vs the overall): sports cars **+123%**, pickups +76%, **US +66%**, **18-24 +54%**, **mileage not reported +35%**, men +6% (women −8%).",
  "**Why:** mostly because **error scales with cost**. The high-error groups have high, volatile costs. Relative to its mean cost the gender gap vanishes "
  "(RMSE / mean: women 2.15, men 2.06). Young drivers and sports cars also have **little data** (3,542 and 1,840 drivers), so their interaction terms rest on few examples.",
  "**Bias is the bigger concern for pricing.** The Elastic Net **over-predicts the cheap markets** (PL +₪217 = +17% of its mean cost, JP +20%, BR +14%) and **under-predicts the US "
  "by ₪248 (−4%)** and motorcycles by ₪249 (−9%). Cause: the penalty shrinks each country's own slopes towards the pooled slope, which the large, expensive US book dominates. "
  "The forest is worse (about +40% in BR, PL and JP). Before deployment I would **re-calibrate per country** (scale predictions so each country's mean matches its observed mean); "
  "this is cheap and keeps the ranking.",
  "**Not trusted:** young or new drivers in sports cars above about ₪400k (the model adds up every surcharge, see #2108), young drivers in US pickups and sports cars, "
  "drivers with missing mileage or claims history. These should go to manual underwriting or telematics, not the point prediction.",
  "**Missingness is predictive and partly a proxy:** missing mileage means ₪5,164 vs ₪2,745, and missing claims history ₪3,920 vs ₪2,986, so the indicators are kept. But the history is "
  "missing for **21% of Brazilian and 15% of Polish drivers vs about 5% elsewhere** (partial registries) and for every new driver, so a missing-history penalty falls partly on "
  "*nationality and youth*, not on behaviour. Better: fill it from external data rather than penalise its absence.",
  f"**Gender:** removing it from the Elastic Net (same nested CV) changes the out-of-fold RMSE from {ga['rmse_with']:,.1f} to {ga['rmse_without']:,.1f}, i.e. not at all. "
  "It is not needed, and gender pricing is illegal in the EU (Test-Achats, 2011), so **I recommend dropping it in production**.")

# ---------------------------------------------------------------- 7
H1("7. Preventing data leakage")
P("The file is an end-of-year snapshot, and the model is used at signing. Leakage was prevented at three levels:")
B("**Columns.** Each field was classified by *when the insurer learns it*. Dropped: `current_premium` (paid by the end of the year, so re-priced after claims), `claim_count` "
  "(claims during the year), `at_fault`, `days_to_settlement`, `police_report_filed` (exist only if a claim happened; even their *missingness* reveals \"no claim\"). "
  "`customer_id_hash` and `agent_code` are dropped as identifiers (`agent_code` is known at signing, but target-encoding it inside the CV pipeline changed the RMSE by ₪0). "
  "Their correlations with the target (0.66 for `claim_count`, 0.58 for premium, 0.53 for days to settlement, vs at most 0.25 for any legitimate field) show how tempting, and how wrong, they would be. "
  "`prepare_data` builds its output from an explicit whitelist, and the notebook asserts that no excluded column survives.",
  "**Preprocessing inside CV.** `prepare_data` learns nothing from data. Everything that *does* learn (median imputation, scaling, one-hot vocabulary and rare-level grouping) "
  "is a step of the sklearn `Pipeline`, and each CV fold refits the whole pipeline on its 9 training folds only. No target encoding is used. The only constants "
  "taken from the full file are the numeric range caps in `prepare_data` (the min/max of each field); they never see the target and only affect values outside "
  "the observed range.",
  "**Tuning and selection.** Elastic Net α / `l1_ratio` are tuned by an *inner* CV inside each outer training fold (nested CV), so outer scores are untouched by tuning. "
  "The forest's leaf size was picked from the CV curve; the final `model.pkl` is refitted on all data only *after* evaluation. "
  "Post-period fields appear in the error analysis only to explain outcomes, never as model inputs.")

# ---------------------------------------------------------------- 8
H1("8. Conclusions, limitations and next steps")
B(f"**Result:** the Elastic Net (delivered) reaches CV RMSE {sh(cv[('Elastic Net','RMSE')]['mean'])}, "
  f"{1 - cv[('Elastic Net','RMSE')]['mean'] / cv[('Baseline linear','RMSE')]['mean']:.1%} better than the linear baseline and "
  f"{1 - cv[('Elastic Net','RMSE')]['mean'] / R['const_rmse']:.0%} better than the mean, and beats the forest ({sh(cv[(rf_name,'RMSE')]['mean'])}) in 9 of 10 folds. "
  "Most of the gain comes from modelling the **multiplicative** structure with pairwise products.",
  "**Key insight:** at the driver level claim cost is mostly luck (R² ≈ 0.26-0.28, train/CV gap). The model's value is in **ranking risk** (pricing tiers, the ₪6k flag, "
  "the age strategy), not in predicting individual claims.",
  "**Limitations:** RMSE is dominated by a few huge claims, so leaderboard-style comparisons are noisy (fold sd ≈ ₪350). Rare segments (young × luxury sports cars) are thinly "
  "covered and the linear model extrapolates there. Shrinkage leaves a small per-country bias. The data is synthetic and one year only, so there is no check of stability over time.",
  "**Next steps:** a model with a log link (Tweedie GLM or gradient boosting on frequency × severity), which matches the multiplicative, zero-inflated target directly; "
  "per-country re-calibration; the three features in 5.4; a temporal validation on a later policy year; dropping gender and monitoring slice bias after deployment.")

# ---------------------------------------------------------------- appendices
story.append(PageBreak())
H1("Appendix A: AI usage log")
table([["Where",
        "My part",
        "What the AI did",
        "How it was verified"],
       ["Project code",
        "Wrote the first version of the project. Asked for the code to be reviewed against the assignment, and for `prepare.py` and `pipelines.py` to be rewritten so that they are easier to read.",
        "Wrote and refactored code in `prepare.py`, `pipelines.py` and the notebook, and fixed the problems it found in the review.",
        "The notebook was re-run from start to end after the refactor, with no errors and the same results as before."],
       ["Leakage decisions",
        "Went over the leakage section, made sure I understood why each field is dropped, for example, changed the unclear term “post-period”.",
        "Pointed out that `current_premium` is also leakage. Tested whether `agent_code` helps when it is encoded inside the CV.",
        "A check in the notebook fails if an excluded column reaches the model. Adding `agent_code` changed RMSE by 0 NIS."],
       ["Data cleaning",
        "Wrote some of the rules, then questioned specific rules the AI suggested, such as the gender mapping, the `km_missing` flag and the +1 inside the logs, and corrected how they are described.",
        "Found some of the invalid values, wrote the cleaning rules and added the limits on numeric ranges.",
        "The notebook prints how many rows each data problem affects."],
       ["Modelling / CV",
        "Set the goal of improving accuracy without overfitting. Decided to retrain the models without gender.",
        "Suggested and added the pairwise products.",
        "All models were compared on the same 10 folds, with nested CV for the Elastic Net. RMSE fell from 6,598 to 6,408 NIS. Adding gender back did not improve it."],
       ["Review and improvement",
        "Asked for independent reviews of the report, then chose which comments to apply and which to handle myself, and which to disregard.",
        "Ran independent AI reviewers that had not seen the project, and applied the corrections I approved.",
        "The reviewers’ comments were checked against the code and data before I chose. Two of the comments turned out to be wrong."],
       ["Interpretation",
        "Questioned every result I could not explain myself, such as Figure 3 and the cost ratios between countries. Rewrote or shortened many passages.",
        "Drafted the explanations, answered my questions and suggested clearer wording.",
        "The numbers in the text were compared with the notebook results, and I verified the explanations."]],
      [2.4, 5.2, 4.9, 4.9], size=7.4)
P("I wrote the first version of the project myself and made the main decisions. I then used AI to review and refactor it. Then I've started using git with the AI's writing most of the commits. From there, the AI wrote and extended some of the code and drafted the text after I've given it a first version of word text, then I verified, corrected and refined the results. For example, I had missed that `current_premium` is a leakage field, and the AI pointed it out.")
H1("Appendix B: the 20 largest out-of-fold errors (Elastic Net)")
rows = [["#", "Kind", "EN pred", "RF pred", "Actual", "Age", "Sex", "Ctry", "Vehicle", "Usage", "HP", "Prior cl.", "Claims*"]]
for o in R["outliers"]:
    rows.append([o["index"], o["kind"], sh(o["pred"]), sh(o["other_pred"]), sh(o["annual_claim_cost"]), o["driver_age"], o["gender"], o["country"],
                 o["vehicle_type"], o["usage_type"], o["engine_hp"], "–" if o["prior_claims_5y"] is None or o["prior_claims_5y"] != o["prior_claims_5y"] else int(o["prior_claims_5y"]),
                 o["claim_count"]])
table(rows, [1.1, 1.0, 1.6, 1.6, 1.7, 0.8, 0.8, 0.9, 1.6, 1.9, 0.9, 1.3, 1.2], size=7)
P("*claim_count is a post-period field, shown only to explain the error; it is never a model input.", cap)
H1("Appendix C: full fairness table (out-of-fold)")
rows = [["Model", "Slice", "Group", "n", "Mean cost", "RMSE", "MAE", "RMSE vs all", "MAE vs all", "Bias"]]
for r in fair:
    rows.append([r["model"], r["slice"], r["group"], f"{r['n']:,}", sh(r["mean_cost"]), sh(r["RMSE"]), sh(r["MAE"]),
                 f"{r['RMSE_vs_overall_%']:+.0f}%", f"{r['MAE_vs_overall_%']:+.0f}%", f"{r['bias']:+,.0f}"])
table(rows, [2.3, 2.0, 1.9, 1.3, 1.6, 1.6, 1.6, 1.7, 1.6, 1.3], size=6.8)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 7.5); canvas.setFillColor(INK2)
    canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"{doc.page}")
    canvas.drawString(1.6 * cm, 1.0 * cm, "Claim-cost prediction · ML final project")
    canvas.restoreState()


doc = SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                        topMargin=1.4 * cm, bottomMargin=1.5 * cm, title="Predicting Annual Motor-Insurance Claim Cost")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote report.pdf")
