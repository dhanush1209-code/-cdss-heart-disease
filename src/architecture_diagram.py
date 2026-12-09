"""Draws the CDSS system architecture diagram (report Figure 1).

Run from the project root:  python src/architecture_diagram.py
Writes figures/fig00_architecture.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig00_architecture.png"
plt.rcParams["font.family"] = "Arial"

fig, ax = plt.subplots(figsize=(17, 10.5))
ax.set_xlim(0, 100); ax.set_ylim(0.5, 61); ax.axis("off")

BLUE, ORANGE, GREEN, PURPLE, RED = "#4C72B0", "#DD8452", "#55A868", "#8172B3", "#C44E52"
LANES = {  # name: (y0, height, face, edge)
    "hospital": (47, 13, "#EEF3FA", BLUE),
    "online": (25.5, 19.5, "#FDF1E7", ORANGE),
    "offline": (3.5, 19.5, "#EDF6EE", GREEN),
}


def lane(key, title, tx=1.5):
    y0, h, face, edge = LANES[key]
    ax.add_patch(FancyBboxPatch((0.5, y0), 84.5, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=face, ec=edge, lw=1.5))
    ax.text(tx, y0 + h - 1.2, title, fontsize=12.5, fontweight="bold", color=edge, va="top")


def box(x, y, w, h, title, body, edge="#555555", lw=1.4, face="white", title_color="#222222"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=face, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h - 1.1, title, ha="center", va="top", fontsize=11,
            fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h - 3.6, body, ha="center", va="top", fontsize=9.2,
            color="#333333", linespacing=1.35)


def label(text, xy, color, ha="center"):
    ax.text(*xy, text, fontsize=9, ha=ha, va="center", color=color, style="italic",
            bbox=dict(fc="white", ec="none", pad=1.2))


def arrow(p_from, p_to, color="#444444", ls="-"):
    ax.annotate("", xy=p_to, xytext=p_from,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, ls=ls,
                                shrinkA=0, shrinkB=0))


def route(points, color, ls="-"):
    """Orthogonal connector through `points`, with an arrowhead on the last segment."""
    xs_, ys_ = zip(*points)
    ax.plot(xs_[:-1], ys_[:-1], color=color, lw=1.6, ls=ls)
    arrow(points[-2], points[-1], color=color, ls=ls)


# ---------------------------------------------------------------- lanes
lane("hospital", "NHS hospital environment")
lane("online", "CDSS inference service (real time, per patient)", tx=21)
lane("offline", "Model development and maintenance (offline)", tx=21)

# ---------------------------------------------------------------- hospital lane
box(3, 48.5, 22, 8.3, "Electronic Health Record (EHR)",
    "Demographics, vital signs, ECG and\nexercise-test results, lab values\n(HL7 FHIR R4 API)", edge=BLUE)
box(57, 48.5, 25, 8.3, "Clinician interface",
    "Cardiologist / triage nurse work list,\nrisk dashboard and EHR alert inbox;\n"
    "clinician accepts or overrides the flag", edge=BLUE)
arrow((57, 52.6), (25, 52.6), color=BLUE)
label("final decision and any override recorded in the patient record", (41, 54.0), BLUE)

# ---------------------------------------------------------------- online lane
W, H, Y = 14.6, 13.2, 27.3
xs = [2.5, 19.0, 35.5, 52.0, 68.5]
online = [
    ("1  Ingestion & validation", "FHIR resources mapped\nto 12 clinical features;\nrange and type checks;\n"
     "impossible values\n(e.g. cholesterol = 0)\nflagged as missing"),
    ("2  Pre-processing", "Pipeline fitted on\ntraining data only:\nmedian / mode imputation,\n"
     "standard scaling,\none-hot encoding"),
    ("3  Risk model", "Selected model (KNN,\nk = 21) outputs\nP(heart disease);\nSVM, Naive Bayes and\n"
     "MLP kept as\nbenchmarks"),
    ("4  Explainability (SHAP)", "Per-patient feature\ncontributions to risk;\nglobal importance for\nclinical audit"),
    ("5  Decision output", "Risk score (0–100%);\nALERT if risk ≥ 0.47\n(sensitivity ≥ 0.90);\n"
     "plain-language\nexplanation report"),
]
for i, (x, (t, b)) in enumerate(zip(xs, online)):
    xai = i == 3
    box(x, Y, W, H, t, b, edge=RED if xai else ORANGE, lw=2.6 if xai else 1.4,
        face="#FFF5F5" if xai else "white", title_color=RED if xai else "#222222")
    if i < 4:
        arrow((x + W, Y + H / 2), (xs[i + 1], Y + H / 2))

# hospital <-> online (vertical, labels sit in the gap between lanes)
arrow((9.8, 48.5), (9.8, Y + H), color=BLUE)
label("patient record via FHIR (on request or when new results arrive)", (10.8, 46.0), BLUE, ha="left")
arrow((75.8, Y + H), (75.8, 48.5), color=BLUE)
label("risk score, alert and explanation", (74.8, 46.0), BLUE, ha="right")

# ---------------------------------------------------------------- offline lane
Yo, Ho = 5.2, 13.6
offline = [
    ("A  Training data store", "De-identified records;\nprototype: UCI Heart\nDisease (920 patients,\n"
     "4 hospitals);\nencrypted, access-logged"),
    ("B  EDA & cleaning", "Distributions, missingness\nby site, outliers,\ncorrelations; drop 'ca';\n"
     "no missing-value flags\n(site shortcut)"),
    ("C  Training & tuning", "imblearn Pipeline;\nGridSearchCV, 5-fold\nstratified CV (ROC-AUC);\n"
     "SMOTE option; MLP\nearly stopping"),
    ("D  Evaluation & testing", "Hold-out test set; bootstrap\nCIs; noise, missing-value\nand 10% prevalence tests;\n"
     "leave-one-hospital-out\nexternal validation"),
    ("E  Model registry", "Versioned pipeline +\nthreshold + model card;\nreleased only after\n"
     "clinical-safety sign-off"),
]
for i, (x, (t, b)) in enumerate(zip(xs, offline)):
    box(x, Yo, W, Ho, t, b, edge=GREEN)
    if i < 4:
        arrow((x + W, Yo + Ho / 2), (xs[i + 1], Yo + Ho / 2))

# deploy: registry -> risk model, routed through the gap between the two lanes
route([(xs[4] + W / 2, Yo + Ho), (xs[4] + W / 2, 24.2), (xs[2] + W / 2, 24.2), (xs[2] + W / 2, Y)], GREEN)
label("deploy fitted pipeline, model and threshold", (59.3, 24.2), GREEN)

# ---------------------------------------------------------------- cross-cutting column
ax.add_patch(FancyBboxPatch((86, 3.5), 13.5, 56.5, boxstyle="round,pad=0,rounding_size=1.2",
                            fc="#F3F0F8", ec=PURPLE, lw=1.5))
ax.text(92.75, 58.8, "Cross-cutting", ha="center", va="top", fontsize=12.5, fontweight="bold", color=PURPLE)
box(87, 34, 11.5, 22, "Monitoring",
    "Prediction and\noverride logging;\nmonthly sensitivity /\nspecificity audit;\ndata-drift checks\n"
    "(feature distributions,\nprevalence);\nretraining or\nrecalibration trigger", edge=PURPLE)
box(87, 5, 11.5, 27, "Governance",
    "UK GDPR: DPIA,\nlawful basis, data\nminimisation;\nNHS DSPT;\nrole-based access;\n"
    "encryption in transit\nand at rest;\naudit trail;\nDCB0129 / DCB0160\nclinical safety;\nhuman in the loop",
    edge=PURPLE)

arrow((xs[4] + W, 37.5), (87, 37.5), color=PURPLE)
label("logs", (85.5, 39.0), PURPLE)
route([(87, 35.2), (85.6, 35.2), (85.6, 1.9), (xs[0] + W / 2, 1.9), (xs[0] + W / 2, Yo)], PURPLE, ls="--")
label("monitoring triggers retraining or recalibration with new local data", (47, 1.9), PURPLE)

fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print("saved", OUT)
