"""Builds the blind benchmark documents (B1-B4) used by run_evaluation.py.

The four documents and the question file benchmark_questions.json were written together, before the engine was
run on them, and were not used to change any rule. Companies, people and figures are fictional.
    python evaluation/benchmark/make_benchmark.py
"""
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib import colors

OUT = Path(__file__).resolve().parent / "docs"
OUT.mkdir(exist_ok=True)


def font(size, bold=False):
    for f in (f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def b1_pdf():
    ss = getSampleStyleSheet()
    H, P = ss["Heading2"], ss["BodyText"]
    story = [Paragraph("Kestrel Logistics (synthetic) - Travel and Expense Policy", ss["Title"]),
             Paragraph("Policy TE-04, effective 1 April 2026. Owner: Finance Operations.", P),
             Paragraph("1. Daily allowance and hotel limits", H),
             Paragraph("Employees on approved business travel receive a daily allowance and may book hotels up to the "
                       "limit for the city tier below.", P), Spacer(1, 6)]
    t = Table([["City tier", "Daily allowance (INR)", "Hotel limit per night (INR)"],
               ["Tier 1", "4,500", "6,000"], ["Tier 2", "3,000", "4,000"], ["Tier 3", "2,000", "2,500"]])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
    story += [t,
              Paragraph("2. Approvals", H),
              Paragraph("Trips longer than 5 days need approval from a Vice President. International travel needs "
                        "approval from the Chief Financial Officer before tickets are booked.", P),
              Paragraph("3. Flights and local travel", H),
              Paragraph("Economy class is mandatory for flights shorter than 6 hours. Use of a personal car is "
                        "reimbursed at 12 INR per kilometre.", P),
              PageBreak(),
              Paragraph("4. Claims", H),
              Paragraph("Expense claims must be submitted within 15 days of returning from the trip. Receipts are "
                        "required for every expense above 500 INR. Claims submitted late are paid only with written "
                        "approval from the department head.", P),
              Paragraph("5. Contacts", H),
              Paragraph("Travel desk: travel@kestrel.example, extension 4410.", P)]
    SimpleDocTemplate(str(OUT / "B1_Travel_Expense_Policy.pdf"), pagesize=A4).build(story)


def b2_png():
    W, Hh = 1280, 760
    im = Image.new("RGB", (W, Hh), (247, 248, 250))
    d = ImageDraw.Draw(im)
    d.text((40, 30), "IT SERVICE DESK - WEEKLY INCIDENT REPORT", font=font(30, True), fill=(20, 30, 50))
    d.text((40, 76), "Week 46, November 2026", font=font(18), fill=(90, 100, 120))
    cards = [("OPEN INCIDENTS", "42"), ("RESOLVED THIS WEEK", "118"), ("MEAN TIME TO RESOLVE", "6.4 h"), ("SLA COMPLIANCE", "93.5%")]
    for i, (k, v) in enumerate(cards):
        x = 40 + i * 305
        d.rounded_rectangle([x, 120, x + 285, 240], 10, outline=(200, 205, 215), fill=(255, 255, 255))
        d.text((x + 18, 138), k, font=font(17, True), fill=(70, 80, 100))
        d.text((x + 18, 180), v, font=font(36, True), fill=(20, 30, 50))
    d.text((40, 290), "Incidents by priority", font=font(22, True), fill=(20, 30, 50))
    cols = [60, 330, 560, 790]
    for j, h in enumerate(["Priority", "Open", "Resolved", "SLA target"]):
        d.text((cols[j], 340), h, font=font(19, True), fill=(70, 80, 100))
    rows = [("P1 Critical", "3", "12", "4 h"), ("P2 High", "11", "39", "8 h"), ("P3 Normal", "28", "67", "24 h")]
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            d.text((cols[j], 400 + i * 60), c, font=font(19), fill=(20, 30, 50))
    d.text((40, 640), "Escalations go to the duty manager on 080-4455-1200.", font=font(18), fill=(70, 80, 100))
    im.save(OUT / "B2_Incident_Dashboard.png")


def b3_txt():
    (OUT / "B3_Vendor_Contract_Summary.md").write_text("""# Supply agreement summary - Northwind Components (synthetic)

## Parties and term
Kestrel Logistics buys packaging parts from Northwind Components. The agreement runs for 24 months starting 1 March 2026.

## Payment
Invoices are paid within 45 days of receipt. Early payment within 10 days earns a 2% discount.

## Delivery and penalties
Late deliveries incur a penalty of 1.5% of the order value per week of delay, capped at 10% of the order value.

## Warranty
All parts carry an 18-month warranty from the date of delivery.

## Termination
Either party may end the agreement with 90 days of written notice.

## Disputes
Disputes are settled by arbitration in Bengaluru under Indian law.
""", encoding="utf-8")


def b4_mp4():
    frames = ["DAY 1 - EQUIPMENT|Collect your laptop from the IT helpdesk in Room 214.",
              "DAY 2 - PRIVACY TRAINING|Complete the data privacy e-learning (45 minutes).",
              "DAY 3 - BUDDY AND VPN|Meet your onboarding buddy and set up the VPN.",
              "WEEK 2 - PAYROLL|Submit your bank details to payroll before the 20th of the month."]
    W, Hh, fps = 1280, 720, 10
    vw = cv2.VideoWriter(str(OUT / "B4_Onboarding_Video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, Hh))
    for f in frames:
        title, body = f.split("|")
        im = Image.new("RGB", (W, Hh), (255, 255, 255))
        d = ImageDraw.Draw(im)
        d.text((80, 220), title, font=font(54, True), fill=(15, 40, 70))
        d.text((80, 330), body, font=font(32), fill=(30, 30, 30))
        arr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        for _ in range(fps * 3):
            vw.write(arr)
    vw.release()


if __name__ == "__main__":
    b1_pdf(); b2_png(); b3_txt(); b4_mp4()
    print("written to", OUT)
