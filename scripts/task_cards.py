#!/usr/bin/env python3
"""The task cards of Figs 1, 3 and 4: one released question per task, drawn by RDKit.

Each card shows one question of the released benchmark, chosen by its sample_id:
its molecules as RDKit draws them from the question's own SMILES (so wedges and
atom labels agree with the string by construction), the question as the model
receives it, and the expected answer in the format the task asks for. Left out
of the question are the system prompt, the few-shot examples and the closing
line that gives the answer format; the answer box shows that format instead.
Atom numbers of the charge tasks are the atom-map numbers of the SMILES, drawn
in red beside their atoms.

The figures are laid out at their printed size (the text width of the
Scientific Reports template, 17.59 cm), so every size below is in points as
printed. They are written as SVG and converted to PDF with rsvg-convert, which
embeds the Noto fonts as TrueType: no Type 3 fonts.

  .venv/bin/python scripts/task_cards.py
      -> output/figures/cards_{tautomers,stereochemistry,charges}.pdf
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import ImageFont
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")
rdDepictor.SetPreferCoordGen(True)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "figures"

# ---------------------------------------------------------------- the questions

CARDS = {
    "tautomers": [
        ("TPR", "Tautomer pair recognition", "tautomer_detection.test.3230"),
        ("TSP", "Tautomer set prediction", "tautomer_enum.test.5000"),
        ("TS", "Tautomer selection", "tautomer_multi_detection.test.3862"),
    ],
    "stereochemistry": [
        ("SRel", "Stereo-relationship classification", "chirality_enantiomer.test.71"),
        ("CIP", "CIP descriptor assignment", "chirality_rs.test.2014"),
        ("EG", "Enantiomer generation", "chirality_convert.test.4391"),
        ("StC", "Stereocentre counting", "chirality_count.test.2586"),
    ],
    "charges": [
        ("ACS", "Atomic charge sign", "charge_sign.test.2116"),
        ("MNA", "Most-negative atom identification", "charge_comparison.test.78"),
        ("CR", "Charge ranking", "charge_ranking.test.4890"),
        ("AP", "Acidic proton identification", "charge_acidic.test.3835"),
    ],
}
BRANCH = {"tautomers": "tautomers", "stereochemistry": "chirality", "charges": "charges"}

# ---------------------------------------------------------------- the look

WIDTH = 17.59 / 2.54 * 72          # text width of the template, in points
GAP = 7.0                          # between cards
PAD = 7.0                          # inside a card
BOND = 11.5                        # printed bond length of every drawing
INK, MUTED, RULE = "#101828", "#5d6b82", "#cfd5de"
INPUT_BG, ANSWER_BG, NOTE = "#f1f3f6", "#e7f0fb", (0.80, 0.13, 0.10)
SANS, MONO = "Noto Sans", "Noto Sans Mono"
FONT_FILES = {
    (SANS, "normal"): "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    (SANS, "bold"): "/usr/share/fonts/noto/NotoSans-Bold.ttf",
}
HEAD, LABEL, TEXT = 7.5, 6.0, 6.2  # point sizes
LEAD = 1.3                         # line height, in ems


def text_width(text: str, size: float, weight: str = "normal") -> float:
    font = ImageFont.truetype(FONT_FILES[(SANS, weight)], 100)
    return font.getlength(text) * size / 100


def mono_chars(width: float, size: float) -> int:
    return int(width / (0.6 * size))  # Noto Sans Mono advances 600/1000 em


def wrap(text: str, n: int) -> list[str]:
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):
            while len(word) > n:  # a SMILES longer than the line
                if line:
                    lines.append(line)
                    line = ""
                lines.append(word[:n])
                word = word[n:]
            if not line:
                line = word
            elif len(line) + 1 + len(word) <= n:
                line += " " + word
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def svg_text(x, y, text, size, *, family=SANS, weight="normal", fill=INK, spacing=0.0):
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}"{ls} xml:space="preserve">{escape(text)}</text>')


# ---------------------------------------------------------------- molecules

def prepare(smiles: str, notes: bool) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if notes:
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum():
                atom.SetProp("atomNote", str(atom.GetAtomMapNum()))
                atom.SetAtomMapNum(0)
    return mol


def lay_out(mol: Chem.Mol, ref: Chem.Mol | None = None) -> None:
    """2D coordinates; with a reference, the shared skeleton is drawn the same way."""
    rdDepictor.Compute2DCoords(mol)
    if ref is None:
        return
    mcs = rdFMCS.FindMCS([ref, mol], atomCompare=rdFMCS.AtomCompare.CompareElements,
                         bondCompare=rdFMCS.BondCompare.CompareAny, ringMatchesRingOnly=False,
                         timeout=10)
    if mcs.numAtoms >= 3:
        query = Chem.MolFromSmarts(mcs.smartsString)
        rdDepictor.GenerateDepictionMatching2DStructure(mol, ref, -1, query, True)


class Drawing:
    """A molecule drawn at the common bond length; .w and .h in points."""

    def __init__(self, mol: Chem.Mol, scale: float = 1.0):
        conf = mol.GetConformer()
        xs = [conf.GetAtomPosition(i).x for i in range(mol.GetNumAtoms())]
        ys = [conf.GetAtomPosition(i).y for i in range(mol.GetNumAtoms())]
        lengths = [(conf.GetAtomPosition(b.GetBeginAtomIdx()) - conf.GetAtomPosition(b.GetEndAtomIdx())).Length()
                   for b in mol.GetBonds()]
        unit = sum(lengths) / len(lengths) if lengths else 1.0  # 1.0 for CoordGen, 1.5 for RDKit's own
        bond = BOND * scale
        margin = 10.0 * scale  # room for atom labels and notes beyond the atom positions
        self.w = (max(xs) - min(xs)) / unit * bond + 2 * margin
        self.h = (max(ys) - min(ys)) / unit * bond + 2 * margin
        drawer = rdMolDraw2D.MolDraw2DSVG(int(round(self.w)), int(round(self.h)))
        opts = drawer.drawOptions()
        opts.clearBackground = False
        opts.fixedBondLength = bond
        opts.padding = 0.0
        opts.bondLineWidth = 1.0
        opts.scaleBondWidth = False
        opts.fixedFontSize = int(round(7 * scale))
        opts.annotationColour = NOTE
        opts.annotationFontScale = 0.85
        opts.multipleBondOffset = 0.18
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        self.w, self.h = int(round(self.w)), int(round(self.h))
        self.body = svg.split("<!-- END OF HEADER -->", 1)[1].rsplit("</svg>", 1)[0]

    def at(self, x: float, y: float) -> str:
        return f'<g transform="translate({x:.2f},{y:.2f})">{self.body}</g>'


# ---------------------------------------------------------------- one card

def question_core(sample: dict) -> str:
    core = sample["input"].split("Now answer the question below.")[-1].strip()
    return re.split(r"\s*Respond with JSON only", core)[0].strip()


def expected(sample: dict) -> str:
    task, out = sample["task"], sample["raw_output"]
    if task == "tautomer_enumeration":
        return json.dumps({"smiles": sample["ground_truth_smiles"]})
    if task == "chirality_convert":
        return json.dumps({"smiles": out})
    if task == "chirality_count":
        return json.dumps({"count": int(out)})
    if task == "charge_ranking":
        return json.dumps({"ranking": json.loads(out)})
    return json.dumps({"answer": out})


def molecules(sample: dict) -> tuple[list[tuple[str, Drawing]], list[tuple[str, Drawing]]]:
    """(label, drawing) pairs for the question, and for the answer where it is a structure."""
    task = sample["task"]
    notes = sample["task"].startswith("charge_")
    if "pair_smiles" in sample:
        first, second = (prepare(s, notes) for s in sample["pair_smiles"])
        lay_out(first)
        lay_out(second, first)
        return [("MOLECULE 1", Drawing(first)), ("MOLECULE 2", Drawing(second))], []
    query = prepare(sample["raw_input"], notes)
    lay_out(query)
    if task == "tautomer_multi_detection":
        shown = [("QUERY", Drawing(query))]
        for letter, smi in sample["choices"].items():
            mol = prepare(smi, False)
            lay_out(mol, query)
            shown.append((letter, Drawing(mol)))
        return shown, []
    if task == "tautomer_enumeration":
        answer = []
        for smi in sample["ground_truth_smiles"]:
            mol = prepare(smi, False)
            lay_out(mol, query)
            answer.append(("", Drawing(mol, 0.8)))
        return [("INPUT", Drawing(query))], answer
    if task == "chirality_convert":
        out = prepare(sample["raw_output"], False)
        lay_out(out, query)
        return [("INPUT", Drawing(query)), ("EXPECTED OUTPUT", Drawing(out))], []
    label = "INPUT (WRITTEN WITHOUT STEREO TAGS)" if task == "chirality_count" else "INPUT"
    return [(label, Drawing(query))], []


def card(abbr: str, name: str, sample: dict, width: float) -> tuple[float, callable]:
    """Height of the card and a function drawing it at (x, y)."""
    inner = width - 2 * PAD
    shown, answer_mols = molecules(sample)
    arrow = sample["task"] == "chirality_convert"
    n_in = mono_chars(inner - 8, TEXT)
    q_lines = wrap(question_core(sample), n_in)
    a_lines = wrap(expected(sample), n_in)
    line = TEXT * LEAD

    # vertical plan
    y_head = PAD + HEAD
    y_mols = y_head + 6
    mol_h = max(d.h for _, d in shown) + LABEL + 3
    y_in_label = y_mols + mol_h + 4
    y_in_box = y_in_label + 3
    in_box_h = len(q_lines) * line + 5
    y_ans_label = y_in_box + in_box_h + 8
    y_ans_mols = y_ans_label + 3
    ans_mol_h = max((d.h for _, d in answer_mols), default=0)
    y_ans_box = y_ans_mols + ans_mol_h + (2 if answer_mols else 0)
    ans_box_h = len(a_lines) * line + 5
    height = y_ans_box + ans_box_h + PAD

    # horizontal plan of the molecule row: spread over the width, labels above
    total = sum(d.w for _, d in shown) + (18 if arrow else 0)
    spare = max(inner - total, 0)
    step = spare / max(len(shown), 1)

    def draw(x0: float, y0: float, h: float) -> str:
        out = [f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{width:.2f}" height="{h:.2f}" rx="4" '
               f'fill="white" stroke="{RULE}" stroke-width="0.6"/>']
        x = x0 + PAD
        out.append(svg_text(x, y0 + y_head, abbr, HEAD, weight="bold"))
        out.append(svg_text(x + text_width(abbr + " ", HEAD, "bold"), y0 + y_head,
                            f"· {name}", HEAD))
        cx = x0 + PAD + step / 2
        for i, (label, d) in enumerate(shown):
            top = y0 + y_mols + LABEL + 3
            if label:
                out.append(svg_text(cx, y0 + y_mols + LABEL, label, LABEL, fill=MUTED, spacing=0.3))
            out.append(d.at(cx, top + (mol_h - LABEL - 3 - d.h) / 2))
            cx += d.w + step
            if arrow and i == 0:
                ay = top + (mol_h - LABEL - 3) / 2
                ax = cx - step / 2 - 2
                out.append(f'<path d="M{ax - 9:.2f},{ay:.2f} H{ax + 7:.2f}" stroke="{INK}" '
                           f'stroke-width="0.8"/><path d="M{ax + 9:.2f},{ay:.2f} l-4,-2 v4 z" fill="{INK}"/>')
                cx += 18
        out.append(svg_text(x, y0 + y_in_label, "MODEL INPUT (ABRIDGED)", LABEL, fill=MUTED, spacing=0.3))
        out.append(f'<rect x="{x:.2f}" y="{y0 + y_in_box:.2f}" width="{inner:.2f}" height="{in_box_h:.2f}" '
                   f'rx="2.5" fill="{INPUT_BG}"/>')
        for i, text in enumerate(q_lines):
            out.append(svg_text(x + 4, y0 + y_in_box + 2.5 + TEXT + i * line - 0.6, text, TEXT, family=MONO))
        out.append(svg_text(x, y0 + y_ans_label, "EXPECTED ANSWER", LABEL, fill=MUTED, spacing=0.3))
        ax = x
        for _, d in answer_mols:
            out.append(d.at(ax, y0 + y_ans_mols))
            ax += d.w + 2
        out.append(f'<rect x="{x:.2f}" y="{y0 + y_ans_box:.2f}" width="{inner:.2f}" height="{ans_box_h:.2f}" '
                   f'rx="2.5" fill="{ANSWER_BG}"/>')
        for i, text in enumerate(a_lines):
            out.append(svg_text(x + 4, y0 + y_ans_box + 2.5 + TEXT + i * line - 0.6, text, TEXT, family=MONO))
        return "\n".join(out)

    return height, draw


# ---------------------------------------------------------------- one figure

def figure(name: str) -> Path:
    bench = {s["sample_id"]: s for s in json.loads(
        (ROOT / f"Branches/{BRANCH[name]}/benchmark/benchmark.json").read_text())}
    half = (WIDTH - GAP) / 2
    specs = CARDS[name]
    # Two cards a row; a third card of the tautomers spans the width (five drawings).
    rows = [specs[i:i + 2] for i in range(0, len(specs), 2)]
    parts, y = [], 0.0
    for row in rows:
        width = WIDTH if len(row) == 1 else half
        cards = [card(abbr, title, bench[sid], width) for abbr, title, sid in row]
        h = max(c[0] for c in cards)
        for i, (_, draw) in enumerate(cards):
            parts.append(draw(i * (half + GAP), y, h))
        y += h + GAP
    height = y - GAP + 1
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH + 1:.2f}pt" height="{height:.2f}pt" '
           f'viewBox="-0.5 -0.5 {WIDTH + 1:.2f} {height:.2f}">\n' + "\n".join(parts) + "\n</svg>\n")
    path_svg = OUT / f"cards_{name}.svg"
    path_svg.write_text(svg)
    path_pdf = OUT / f"cards_{name}.pdf"
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(path_pdf), str(path_svg)], check=True)
    return path_pdf


# ---------------------------------------------------------------- Fig. 2

ACCENT = "#0e7490"


def smiles_box(x, y, w, smiles, size=7.5):
    """A SMILES in a grey box, its @ tokens in the accent colour."""
    h = size * 2.0
    parts = re.split(r"(@+)", smiles)
    spans = "".join(f'<tspan fill="{ACCENT}" font-weight="bold">{p}</tspan>' if p.startswith("@")
                    else escape(p) for p in parts if p)
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="2.5" fill="{INPUT_BG}"/>'
            f'<text x="{x + 6:.2f}" y="{y + h / 2 + size * 0.36:.2f}" font-family="{MONO}" font-size="{size}" '
            f'fill="{INK}">{spans}</text>'), h


def chip(x, y, text):
    w = text_width(text, 6.5, "bold") + 8
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="11" rx="2" fill="{ANSWER_BG}"/>'
            + svg_text(x + 4, y + 8, text, 6.5, weight="bold", fill="#1d4e89"))


def chirality_figure() -> Path:
    """(a) @ -> @@ at a fixed atom order inverts the centre; (b) two atom orders, one stereoisomer."""
    global BOND
    saved, BOND = BOND, 21.0
    ref = Chem.MolFromSmiles("F[C@H](Cl)Br")
    lay_out(ref)
    mols = {}
    for smi in ("F[C@H](Cl)Br", "F[C@@H](Cl)Br", "Cl[C@@H](F)Br"):
        mol = Chem.MolFromSmiles(smi)
        lay_out(mol, ref)
        mols[smi] = Drawing(mol)
    BOND = saved
    half = (WIDTH - 14) / 2
    parts = []
    # (a)
    parts.append(svg_text(0, 9, "(a) Changing @ to @@ inverts the centre", HEAD, weight="bold"))
    parts.append(svg_text(0, 19, "The atom order stays the same", TEXT, fill=MUTED))
    col = (half - 30) / 2
    card_h = max(d.h for d in mols.values()) + 18
    for i, (smi, label) in enumerate((("F[C@H](Cl)Br", "CIP: R"), ("F[C@@H](Cl)Br", "CIP: S"))):
        x = i * (col + 30)
        box, bh = smiles_box(x, 28, col, smi)
        parts.append(box)
        y = 28 + bh + 6
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{col:.2f}" height="{card_h:.2f}" rx="4" '
                     f'fill="white" stroke="{RULE}" stroke-width="0.6"/>')
        d = mols[smi]
        parts.append(d.at(x + (col - d.w) / 2, y + 2))
        parts.append(chip(x + 5, y + card_h - 15, label))
    mid_x, mid_y = col + 15, 28 + 15 + 6 + card_h / 2
    parts.append(f'<path d="M{mid_x - 10:.2f},{mid_y:.2f} H{mid_x + 10:.2f}" stroke="{MUTED}" stroke-width="0.8"/>'
                 f'<path d="M{mid_x - 12:.2f},{mid_y:.2f} l4,-2 v4 z M{mid_x + 12:.2f},{mid_y:.2f} l-4,-2 v4 z" fill="{MUTED}"/>')
    parts.append(svg_text(mid_x - text_width("mirror", LABEL) / 2, mid_y - 4, "mirror", LABEL, fill=MUTED))
    bottom = 28 + 15 + 6 + card_h
    # the rule between the halves
    parts.append(f'<path d="M{half + 7:.2f},0 V{bottom:.2f}" stroke="{RULE}" stroke-width="0.6"/>')
    # (b)
    x0 = half + 14
    parts.append(svg_text(x0, 9, "(b) @ and @@ encode the neighbour order, not R/S", HEAD, weight="bold"))
    parts.append(svg_text(x0, 19, "Another atom order can describe the same stereoisomer", TEXT, fill=MUTED))
    box_w = half * 0.42
    d = mols["Cl[C@@H](F)Br"]
    card_x, card_w = x0 + half - (d.w + 10), d.w + 10
    card_y = 28 + 15 + 6
    centre = card_y + card_h / 2
    for i, smi in enumerate(("F[C@H](Cl)Br", "Cl[C@@H](F)Br")):
        y = centre - 22 + i * 30
        box, bh = smiles_box(x0, y - 7.5, box_w, smi)
        parts.append(box)
        bx, tip = x0 + box_w + 4, card_x - 6
        parts.append(f'<path d="M{bx:.2f},{y:.2f} H{bx + 10:.2f} L{tip - 14:.2f},{centre:.2f} H{tip - 3:.2f}" '
                     f'fill="none" stroke="{MUTED}" stroke-width="0.8"/>')
    parts.append(f'<path d="M{card_x - 4:.2f},{centre:.2f} l-5,-2.5 v5 z" fill="{MUTED}"/>')
    parts.append(f'<rect x="{card_x:.2f}" y="{card_y:.2f}" width="{card_w:.2f}" height="{card_h:.2f}" rx="4" '
                 f'fill="white" stroke="{RULE}" stroke-width="0.6"/>')
    parts.append(d.at(card_x + 5, card_y + 2))
    parts.append(chip(card_x + 5, card_y + card_h - 15, "CIP: R"))
    note = "Same stereoisomer"
    parts.append(svg_text(card_x + (card_w - text_width(note, TEXT, "bold")) / 2, bottom + 10, note, TEXT,
                          weight="bold", fill="#1d4e89"))
    height = bottom + 14
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH + 1:.2f}pt" height="{height:.2f}pt" '
           f'viewBox="-0.5 -0.5 {WIDTH + 1:.2f} {height:.2f}">\n' + "\n".join(parts) + "\n</svg>\n")
    path_svg = OUT / "chirality_tags.svg"
    path_svg.write_text(svg)
    path_pdf = OUT / "chirality_tags.pdf"
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(path_pdf), str(path_svg)], check=True)
    return path_pdf


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or [*CARDS, "chirality"]
    for name in names:
        print(chirality_figure() if name == "chirality" else figure(name))
