"""Writes figures/architecture.drawio (Figure 1), editable in draw.io or the VS Code Draw.io extension.

Run from the project root:  python src/architecture_drawio.py
Export from draw.io (File > Export as > PNG, zoom 300%) to figures/fig00_architecture.png.
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "figures" / "architecture.drawio"

BLUE = "fillColor=#dae8fc;strokeColor=#6c8ebf;"
YELLOW = "fillColor=#fff2cc;strokeColor=#d6b656;"
RED = "fillColor=#f8cecc;strokeColor=#b85450;strokeWidth=2;"
GREEN = "fillColor=#d5e8d4;strokeColor=#82b366;"
PURPLE = "fillColor=#e1d5e7;strokeColor=#9673a6;"
BOX = "rounded=1;whiteSpace=wrap;html=1;arcSize=8;fontSize=15;"
DB = "shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;size=10;fontSize=15;"
LANE = ("swimlane;horizontal=0;startSize=52;html=1;fontStyle=1;fontSize=15;fillColor=#f5f5f5;"
        "strokeColor=#666666;swimlaneFillColor=#ffffff;")
EDGE = "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;fontSize=13;labelBackgroundColor=#ffffff;"

cells = []


def vertex(id_, label, x, y, w, h, style, parent="1"):
    cells.append(f'<mxCell id="{id_}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" vertex="1" '
                 f'parent="{parent}"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def edge(id_, src, tgt, label="", style="", points=(), ex=None, ey=None, nx=None, ny=None, pos=None):
    s = EDGE + style
    if ex is not None:
        s += f"exitX={ex};exitY={ey};exitDx=0;exitDy=0;"
    if nx is not None:
        s += f"entryX={nx};entryY={ny};entryDx=0;entryDy=0;"
    pts = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points)
    pts = f'<Array as="points">{pts}</Array>' if pts else ""
    xpos = f'x="{pos}" ' if pos is not None else ""
    cells.append(f'<mxCell id="{id_}" value="{escape(label)}" style="{s}" edge="1" parent="1" source="{src}" '
                 f'target="{tgt}"><mxGeometry {xpos}relative="1" as="geometry">{pts}</mxGeometry></mxCell>')


def text(title, detail):
    return f'<b>{title}</b><br><font style="font-size:13px">{detail}</font>'


W = 1035                              # lane width; step boxes are 165 wide with 30 px gaps
XS = [70, 265, 460, 655, 850]         # x of the five columns (centres at x + 82.5)
CX = [x + 82.5 for x in XS]

# ---- lanes (children use coordinates relative to their lane)
vertex("hosp", "NHS hospital", 0, 0, W, 150, LANE)
vertex("inf", "Inference service<br>(real time)", 0, 170, W, 160, LANE)
vertex("dev", "Model development<br>(offline)", 0, 350, W, 160, LANE)
vertex("ops", "Monitoring &amp;<br>governance", 0, 530, W, 120, LANE + "fillColor=#f5f5f5;")

# ---- hospital
vertex("ehr", text("EHR system", "patient records<br>(HL7 FHIR API)"), CX[0] - 80, 25, 160, 105, DB + BLUE, "hosp")
vertex("dash", text("Clinician dashboard", "work list, alert inbox;<br>accept or override"), CX[4] - 92.5, 40, 185, 70,
       BOX + BLUE, "hosp")
vertex("doc", "Clinician", CX[4] - 165, 26, 26, 40,
       "shape=umlActor;verticalLabelPosition=bottom;verticalAlign=top;html=1;fontSize=13;", "hosp")

# ---- inference service, steps 1-5
steps = [("s1", "1. Ingest &amp; validate", "FHIR record to<br>12 features; checks"),
         ("s2", "2. Pre-process", "impute, scale,<br>one-hot encode"),
         ("s3", "3. Risk model", "KNN (k = 21)<br>P(heart disease)"),
         ("s4", "4. Explain (SHAP)", "top reasons for<br>this patient"),
         ("s5", "5. Decision output", "risk %, alert if &ge; 0.47,<br>reasons report")]
for x, (id_, t, d) in zip(XS, steps):
    vertex(id_, text(t, d), x, 40, 165, 85, BOX + (RED if id_ == "s4" else YELLOW), "inf")
for a, b in zip(["s1", "s2", "s3", "s4"], ["s2", "s3", "s4", "s5"]):
    edge(f"e_{a}{b}", a, b)

# ---- model development, A-E
dev = [("A", "A. Training data", "de-identified;<br>UCI, 920 patients", DB),
       ("B", "B. EDA &amp; cleaning", "missingness by site,<br>outliers", BOX),
       ("C", "C. Train &amp; tune", "pipeline + grid search,<br>5-fold CV", BOX),
       ("D", "D. Evaluate &amp; test", "test set, robustness,<br>unseen hospital", BOX),
       ("E", "E. Model registry", "model, threshold,<br>model card", DB)]
for x, (id_, t, d, shape) in zip(XS, dev):
    if shape is DB:
        vertex(id_, text(t, d), x, 30, 165, 105, shape + GREEN, "dev")
    else:
        vertex(id_, text(t, d), x, 40, 165, 85, shape + GREEN, "dev")
for a, b in zip("ABCD", "BCDE"):
    edge(f"e_{a}{b}", a, b)

# ---- monitoring & governance
vertex("gov", text("Governance", "UK GDPR (DPIA), NHS DSPT, DCB0129 / DCB0160<br>clinical safety, human in the loop"),
       70, 22, 470, 76, BOX + PURPLE, "ops")
vertex("mon", text("Monitoring", "prediction and override logs,<br>monthly sensitivity audit, drift checks"),
       585, 22, 430, 76, BOX + PURPLE, "ops")

# ---- data flow between layers (absolute coordinates for waypoints)
edge("e_rec", "ehr", "s1", "patient record", ex=0.5, ey=1, nx=0.5, ny=0, pos=0.4)
edge("e_out", "s5", "dash", "risk + reasons", ex=0.5, ey=0, nx=0.5, ny=1, pos=-0.4)
edge("e_dec", "dash", "ehr", "decision recorded", ex=0, ey=0.86, nx=1, ny=round((40 + 0.86 * 70 - 25) / 105, 3))
edge("e_dep", "E", "s3", "deploy after safety sign-off", "dashed=1;", [(CX[4], 340), (CX[2], 340)], 0.5, 0, 0.5, 1)
MON_Y = 530 + 22                      # top of the Monitoring box (absolute)
edge("e_log", "s5", "mon", "prediction logs", "horizontal=0;", [(W + 25, 252.5), (W + 25, MON_Y + 0.3 * 76)], 1, 0.5, 1, 0.3)
edge("e_ovr", "dash", "mon", "override logs", "horizontal=0;", [(W + 50, 75), (W + 50, MON_Y + 0.75 * 76)], 1, 0.5, 1, 0.75)
edge("e_use", "doc", "dash", "", "endArrow=none;endFill=0;", (), 1, 0.5, 0, round((26 + 20 - 40) / 70, 3))
edge("e_re", "mon", "A", "retrain / recalibrate trigger", "dashed=1;strokeColor=#9673a6;fontColor=#9673a6;",
     [(585 + 215, 520), (CX[0], 520)], 0.5, 0, 0.5, 1)

xml = ('<mxfile host="Electron"><diagram id="cdss" name="CDSS architecture">'
       '<mxGraphModel dx="1100" dy="700" grid="1" gridSize="10" guides="1" page="0" math="0" shadow="0">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
       '</root></mxGraphModel></diagram></mxfile>')
OUT.write_text(xml, encoding="utf-8")
print("Saved", OUT)
