"""Build main_icml.tex (ICML 2027 two-column format) from the shared body of main.tex.

    python make_icml.py && tectonic main_icml.tex
"""
import re

EMAIL = "aromanan@umich.edu"
CODE_URL = "\\url{https://github.com/Mack-26/comoving-frame-pinns}"

src = open("main.tex").read()
abstract = src[src.index("\\begin{abstract}"):src.index("\\end{abstract}") + len("\\end{abstract}")]
body = src[src.index("\\end{abstract}") + len("\\end{abstract}"):src.index("\\bibliographystyle")]
appendix = src[src.index("\\appendix"):src.index("\\end{document}")]

# wide floats span both columns in the two-column ICML layout
WIDE_FIGS = ["figures/fig1.pdf", "figures/peclet.pdf", "figures/frontier.pdf"]
WIDE_TABS = ["tab:main", "tab:plugin", "tab:convection", "tab:2d", "tab:etex"]


def widen(text):
    out = []
    for block in re.split(r"(\\begin\{(?:figure|table)\}\[[^\]]*\].*?\\end\{(?:figure|table)\})", text, flags=re.S):
        if block.startswith("\\begin{figure}") and any(f in block for f in WIDE_FIGS):
            block = block.replace("\\begin{figure}", "\\begin{figure*}", 1).replace("\\end{figure}", "\\end{figure*}")
        if block.startswith("\\begin{table}") and any(t in block for t in WIDE_TABS):
            block = block.replace("\\begin{table}", "\\begin{table*}", 1).replace("\\end{table}", "\\end{table*}")
        if block.startswith("\\begin{figure}") and "figures/audit.pdf" in block:
            block = block.replace("width=0.62\\linewidth", "width=\\columnwidth")
        out.append(block)
    return "".join(out)


preamble = r"""\documentclass{article}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\newcommand{\theHalgorithm}{\arabic{algorithm}}
\usepackage{icml2027}          % submission: anonymous, line numbers
\usepackage{iftex}
\ifXeTeX\usepackage{fontspec}\setmainfont{texgyretermes}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]\fi   % local XeTeX builds: Times metrics as in pdfLaTeX
\usepackage{amsmath,amssymb,mathtools,amsthm}
\usepackage[capitalize,noabbrev]{cleveref}
\usepackage{xcolor}
\usepackage{multirow}
\usepackage{enumitem}
\newtheorem{proposition}{Proposition}
\newtheorem{lemma}{Lemma}
\newtheorem{remark}{Remark}
\makeatletter\let\inputtable\@@input\makeatother  % primitive input: safe inside tabular
\newcommand{\todo}[1]{\textcolor{red}{[TODO: #1]}}
\newcommand{\res}[1]{#1}
\newcommand{\colr}{CoLR-PINN}
\input{numbers.tex}
\icmltitlerunning{Frame Matters: Learned Coordinate Frames for PINNs}

\begin{document}
\twocolumn[
  \icmltitle{Frame Matters: Learned Coordinate Frames Overcome\\
  Spectral Bias in Physics-Informed Neural Networks}
  \icmlsetsymbol{equal}{*}
  \begin{icmlauthorlist}
    \icmlauthor{Anonymous Authors}{anon}
  \end{icmlauthorlist}
  \icmlaffiliation{anon}{Anonymous Institution}
  \icmlcorrespondingauthor{Anonymous Authors}{anon@example.com}
  \icmlkeywords{physics-informed neural networks, parsimony, low rank, transport, inverse problems, forecasting}
  \vskip 0.3in
]
\printAffiliationsAndNotice{}
"""

end_sections = r"""
\section*{AI Use Statement}
\todo{Authors to finalise. Draft:} AI assistants (large language models) were used extensively in this work: for
literature search and citation verification, for writing and running experiment code, for analysing results and for
drafting text and figures. The authors directed the research, checked every claim, number and citation, and take full
responsibility for the content.

\section*{Impact Statement}
This work aims to make physics-informed models of pollutant transport more reliable when data are scarce, which could
support air-quality forecasting and emergency response to accidental releases. Forecasts from any such model should
be used alongside established operational systems; errors in identified winds or diffusivities can mislead decisions
if the model is applied outside the conditions it was validated for (Section~\ref{sec:discussion}).

\bibliographystyle{icml2027}
\bibliography{references}

\newpage
\onecolumn
"""

software = r"""
\section{Software and data}\label{app:software}
Code, configuration files, per-run results and scripts that regenerate every table and figure are provided as
supplementary material and at an anonymous repository \todo{anonymous URL}. ETEX-1 data are from the JRC archive and
CAPTEX data from the NOAA ARL DATEM archive; wind records are from the Open-Meteo historical archive (ERA5) and the
NCEP/NCAR reanalysis (NOAA PSL).
"""
app2 = appendix.replace("\\appendix", "\\appendix\n" + software, 1)
doc = preamble + abstract + widen(body) + end_sections + app2 + "\\end{document}\n"

# ---------------------------------------------------------------- non-anonymous arXiv preprint (main_preprint.tex)
pre = (preamble.replace("\\usepackage{icml2027}          % submission: anonymous, line numbers",
                        "\\usepackage[preprint]{icml2027}  % arXiv preprint: authors shown, no line numbers")
       .replace("\\icmlauthor{Anonymous Authors}{anon}", "\\icmlauthor{Manan Arora}{umich}")
       .replace("\\icmlaffiliation{anon}{Anonymous Institution}", "\\icmlaffiliation{umich}{University of Michigan, Ann Arbor, MI, USA}")
       .replace("\\icmlcorrespondingauthor{Anonymous Authors}{anon@example.com}", "\\icmlcorrespondingauthor{Manan Arora}{" + EMAIL + "}"))
end_pre = end_sections[end_sections.index("\\section*{Impact Statement}"):]
end_pre = ("\n\\section*{Acknowledgements}\nAI assistants were used for code development, literature search and editing; "
           "the author verified all results, numbers and citations and takes full responsibility for the content.\n\n" + end_pre)
sw_pre = software.replace("at an anonymous repository \\todo{anonymous URL}", "at " + CODE_URL)
app_pre = appendix.replace("\\appendix", "\\appendix\n" + sw_pre, 1)
open("main_preprint.tex", "w").write(pre + abstract + widen(body) + end_pre + app_pre + "\\end{document}\n")
print("wrote main_preprint.tex")
open("main_icml.tex", "w").write(doc)
print("wrote main_icml.tex")

# ---------------------------------------------------------------- arXiv source: pdfLaTeX-only, tables inlined, .bbl inlined
import sys
if "--arxiv" in sys.argv:
    out = sys.argv[sys.argv.index("--arxiv") + 1]
    s = open("main_preprint.tex").read()
    s = "\n".join(l for l in s.split("\n") if not l.startswith("\\ifXeTeX"))           # local XeTeX font line
    s = re.sub(r"\\inputtable (tab_[A-Za-z0-9_]+\.tex)", lambda m: open(m.group(1)).read().strip(), s)
    s = re.sub(r"\\input\{(tab_[A-Za-z0-9_]+\.tex)\}", lambda m: open(m.group(1)).read().strip(), s)
    s = s.replace("\\bibliography{references}", "\\input{main.bbl}")
    assert not re.search(r"\\input(table)?[ {]tab_", s) and "fontspec" not in s
    open(out, "w").write(s)
    print("wrote", out)
