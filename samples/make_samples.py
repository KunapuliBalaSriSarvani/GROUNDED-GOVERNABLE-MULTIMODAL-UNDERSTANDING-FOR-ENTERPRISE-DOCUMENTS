"""Demo Office files (fictional company): Word policy with an embedded dashboard picture, Excel budget, PowerPoint
review with speaker notes.   python samples/make_samples.py"""
from pathlib import Path

FIX = Path(__file__).resolve().parent.parent / "backend" / "tests" / "fixtures"


def fixture_path(name):
    return FIX / name


def main():
    d = Path(__file__).resolve().parent
    import docx, openpyxl
    from docx.shared import Inches
    from pptx import Presentation
    from pptx.util import Inches as PI

    w = docx.Document()
    w.add_heading("Remote Work Policy", 0)
    w.add_heading("Eligibility", 1)
    w.add_paragraph("Employees become eligible for remote work after completing 90 days of service.")
    w.add_heading("Equipment", 1)
    w.add_paragraph("The company provides a laptop and reimburses internet costs up to 1,200 INR per month.")
    t = w.add_table(rows=3, cols=3)
    for r, row in enumerate([["Grade", "Remote days per week", "Approver"], ["G1-G3", "2", "Team Lead"],
                             ["G4-G6", "3", "Department Head"]]):
        for c, v in enumerate(row):
            t.cell(r, c).text = v
    w.add_heading("Dashboard snapshot", 1)
    w.add_picture(str(fixture_path("02_Operations_Dashboard.png")), width=Inches(6))
    w.sections[0].footer.paragraphs[0].text = "Document HR-RW-07 version 3"
    w.save(d / "Remote_Work_Policy.docx")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Budget 2026"
    ws.append(["Department", "Budget (INR lakh)", "Spent (INR lakh)"])
    for row in [("Marketing", 120, 95), ("Engineering", 340, 310), ("Finance", 60, 41), ("Legal", 45, 44)]:
        ws.append(row)
    ws2 = wb.create_sheet("Vendors")
    ws2.append(["Vendor", "Contract end"])
    ws2.append(["Northwind", "2027-03-31"])
    wb.save(d / "Budget_2026.xlsx")

    p = Presentation()
    s1 = p.slides.add_slide(p.slide_layouts[1])
    s1.shapes.title.text = "Quarterly business review"
    s1.placeholders[1].text = "Revenue grew 18% quarter on quarter."
    s2 = p.slides.add_slide(p.slide_layouts[5])
    s2.shapes.title.text = "Regional performance"
    tb = s2.shapes.add_table(3, 2, PI(1), PI(2), PI(6), PI(1.5)).table
    for r, row in enumerate([["Region", "Orders"], ["North", "1,240"], ["South", "980"]]):
        for c, v in enumerate(row):
            tb.cell(r, c).text = v
    s3 = p.slides.add_slide(p.slide_layouts[1])
    s3.shapes.title.text = "Next steps"
    s3.placeholders[1].text = "Open the Kochi warehouse in March."
    s3.notes_slide.notes_text_frame.text = "The Kochi warehouse needs 14 new staff before opening."
    p.save(d / "QBR_Q3.pptx")
    print("written to", d)


if __name__ == "__main__":
    main()
