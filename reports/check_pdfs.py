"""Check the published PDFs without compiling TeX or running model fits."""
from pathlib import Path

from pypdf import PdfReader

RESULTS = Path(__file__).resolve().parents[1] / "results"


def check(path, pages, heading=None):
    doc = PdfReader(path)
    if len(doc.pages) != pages:
        raise ValueError(f"{path.name}: expected {pages} pages, found {len(doc.pages)}")
    if heading and len(doc.outline) != pages:
        raise ValueError(f"{path.name}: expected one bookmark per page")
    for index, page in enumerate(doc.pages, 1):
        text = page.extract_text()
        if not text.strip() or any(
            c in "\ufffd\u25a1" or (ord(c) < 32 and not c.isspace()) for c in text
        ):
            raise ValueError(f"{path.name} page {index}: missing or damaged text")
        if heading and heading not in " ".join(text.split()):
            raise ValueError(f"{path.name} page {index}: expected header {heading!r}")
    print(f"{path.name}: {pages} pages checked")


if __name__ == "__main__":
    study = RESULTS / "25-source-possessions"
    for samples in (50, 100):
        for draws in (500, 1000):
            check(study / f"Tracking_{samples}_Bootstrap_{draws}_simulation_results.pdf",
                  18, f"{samples} samples / {draws:,} draws")
    check(study / "25_source_possession_simulation_comparison.pdf",
          10, "Four resampling settings")
    figures = RESULTS / "qut-vs-spline-profile-recovery"
    check(figures / "qut_vs_spline_paired_metrics__all100.pdf", 1)
    check(figures / "qut_vs_spline_spatial__b050_p02500_s250__full_game.pdf", 1)
