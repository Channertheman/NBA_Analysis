"""Check the published PDFs without compiling TeX or running model fits."""
from pathlib import Path

from pypdf import PdfReader

RESULTS = Path(__file__).resolve().parents[1] / "results"


def check_map_rows(page, expected, label):
    """Every vector row must draw three 20 by 10 grids."""
    data = page.get_contents().get_data()
    forms = page["/Resources"].get("/XObject", {})
    rows = 0
    for name, ref in forms.items():
        obj = ref.get_object()
        if obj.get("/Subtype") == "/Form" and obj.get_data().count(b" re f") == 600:
            rows += data.count(f"{name} Do".encode())
    if rows != expected:
        raise ValueError(f"{label}: expected {expected} map rows, found {rows}")


def check(path, pages, heading=None, comparison=False):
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
        if heading:
            rows = 1 if index == 1 else 0
            if comparison and 10 <= index <= 17:
                rows = 4
            elif not comparison and 6 <= index <= 13:
                rows = 5
                expected = ["5th percentile", "25th percentile", "Median (50th)",
                            "75th percentile", "95th percentile"]
                labels = [line.split("QUT")[0].strip() for line in text.splitlines()
                          if "QUT" in line and "Spline" in line]
                if labels != expected:
                    raise ValueError(f"{path.name} page {index}: unexpected percentiles {labels}")
            elif not comparison and 14 <= index <= 21:
                rows = 5
            if rows:
                check_map_rows(page, rows, f"{path.name} page {index}")
    print(f"{path.name}: {pages} pages checked")


if __name__ == "__main__":
    study = RESULTS / "25-source-possessions"
    for samples in (50, 100):
        for draws in (500, 1000):
            check(study / f"Tracking_{samples}_Bootstrap_{draws}_simulation_results.pdf",
                  26, f"{samples} samples / {draws:,} draws")
    check(study / "25_source_possession_simulation_comparison.pdf",
          18, "Four resampling settings", comparison=True)
    figures = RESULTS / "qut-vs-spline-profile-recovery"
    check(figures / "qut_vs_spline_paired_metrics__all100.pdf", 1)
    check(figures / "qut_vs_spline_spatial__b050_p02500_s250__full_game.pdf", 1)
