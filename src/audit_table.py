"""Tabella di audit della letteratura (C1) in LaTeX, da risultati/audit_letteratura.csv.

Uscita: paper/latex/tab_audit.tex
Uso: .venv/Scripts/python -I -X utf8 src/audit_table.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import ROOT  # noqa: E402

ORDER = {"SS": 0, "training-free": 1, "FS": 2, "SUP": 3, "-": 9}


def tex(s: str) -> str:
    s = str(s)
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("~", r"$\sim$"),
                 (" to ", r" $\rightarrow$ "), (" x ", r" $\times$ "), ("tau", r"$\tau$")]:
        s = s.replace(a, b)
    return s


def main() -> None:
    d = pd.read_csv(ROOT / "risultati" / "audit_letteratura.csv", keep_default_na=False)
    d["o"] = d.setting.map(ORDER).where(d.key != "this", 99)
    d = d.sort_values(["o", "year", "work"])
    rows = []
    for _, r in d.iterrows():
        cite = "\\textbf{This work}" if r.key == "this" else f"\shortciteA{{{r.key}}}"
        if r.peer_reviewed == "no":
            cite += r"$^\dagger$"
        rows.append(" & ".join([cite, tex(r.setting), tex(r.split_unit), tex(r.held_out_domain),
                                tex(r.length_control), tex(r.metric), tex(r.headline)]) + r" \\")
    body = "\n".join(rows)
    out = r"""\begin{table*}[p]
\centering
\caption{Audit of studies that use the Bosch CNC Machining Dataset (full text read). Setting: SS = semi-supervised (normal data only in training), FS = few-shot with target labels, SUP = supervised (anomalies in training). Held-out domain: M = machine, T = time period, O = operation. Length control: E = whole recordings exposed (e.g.\ padding), U = windows drawn from full recordings without a stated control, C = controlled, n.r.\ = not reported. Headline numbers are as reported and are not comparable across rows. $^\dagger$Not peer reviewed.}
\label{tab:audit}
\scriptsize
\begin{tabular}{p{3.3cm} p{1.2cm} p{3.4cm} p{2.0cm} p{1.1cm} p{1.6cm} p{2.2cm}}
\hline\hline
\textbf{Study} & \textbf{Setting} & \textbf{Split unit / design} & \textbf{Held-out domain} & \textbf{Length} & \textbf{Metric} & \textbf{Headline} \\
\hline
""" + body + r"""
\hline\hline
\end{tabular}
\end{table*}
"""
    (ROOT / "paper" / "latex" / "tab_audit.tex").write_text(out, encoding="utf-8")
    print(f"{len(d)} righe")


if __name__ == "__main__":
    main()
