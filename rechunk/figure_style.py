"""Print dimensions and export settings shared by saved-data reports.

The base install can always make a preview. The explicit paper export uses
LaTeX and verifies the actual fonts in the resulting vector PDF.
"""

from contextlib import contextmanager
import shutil
import subprocess

from .io import atomic

SINGLE = 3.25
DOUBLE = 6.75


@contextmanager
def export_mode(paper):
    """Keep the publication font choice local to one plotting invocation."""
    if paper:
        missing = [
            cmd for cmd in ("latex", "dvipng", "kpsewhich", "pdffonts") if not shutil.which(cmd)
        ]
        if missing:
            raise RuntimeError(
                "Missing paper export tools: "
                + ", ".join(missing)
                + ". See results/ICML_FIGURES.md for setup or omit --paper for a preview."
            )
    import matplotlib as mpl

    mpl.use("Agg")
    with mpl.rc_context({"text.usetex": paper}):
        yield


def paper_style():
    """Use a white canvas and physical point sizes at the intended print width."""
    import matplotlib as mpl

    params = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
        "savefig.bbox": None,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.formatter.useoffset": False,
        "axes.grid": False,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.minor.width": 0.65,
        "ytick.minor.width": 0.65,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.5,
        "lines.markeredgewidth": 1.2,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.handlelength": 2.0,
        "legend.handletextpad": 0.55,
        "legend.columnspacing": 1.3,
        "pdf.use14corefonts": False,
        "pdf.fonttype": 42,
    }
    if mpl.rcParams["text.usetex"]:
        params.update(
            {
                "font.sans-serif": ["Helvetica"],
                "font.serif": ["Times"],
                "font.monospace": ["Courier"],
                "text.latex.preamble": r"\usepackage{amsmath}",
            }
        )
    else:
        params["font.sans-serif"] = ["DejaVu Sans"]
    return mpl.rc_context(params)


def _validate_fonts(listing):
    """Check Poppler's type and embedding columns, including subset fonts."""
    rows = [line for line in listing.splitlines()[2:] if line.strip()]
    invalid = []
    for line in rows:
        # PostScript name, Type 1, encoding, embedded, subset, Unicode, object and generation.
        fields = line.split()
        if len(fields) != 9 or fields[1:3] != ["Type", "1"] or fields[4] != "yes":
            invalid.append(line)
    if not rows or invalid:
        raise ValueError("Expected embedded Type 1 fonts in paper PDF.\n" + "\n".join(invalid))


def save_figure(fig, out, stem, *, dpi=450):
    """Preserve the chosen physical canvas in both formats, including margins."""
    import matplotlib as mpl

    for ext in ("pdf", "png"):
        with atomic(out / f"{stem}.{ext}") as path:
            fig.savefig(path, dpi=dpi, format=ext)
            if ext == "pdf" and mpl.rcParams["text.usetex"]:
                listing = subprocess.check_output(["pdffonts", str(path)], text=True)
                _validate_fonts(listing)
