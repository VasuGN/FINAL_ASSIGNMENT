"""Generates a fictional 3-page employee handbook used to demo and test the assistant."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).parent / "sample_docs" / "halcyon_employee_handbook.pdf"

PAGES = [
    (
        "Section 1: Leave Policy",
        [
            "Annual leave: Full-time employees receive 24 days of paid annual leave per calendar year, "
            "accrued at 2 days per month. Unused annual leave of up to 10 days may be carried forward to the "
            "next January. Any balance above 10 days lapses on 31 March.",
            "Sick leave: Employees receive 12 days of paid sick leave per year. Sick leave does not carry "
            "forward. A medical certificate is required for absences longer than 2 consecutive days.",
            "Parental leave: Eligible mothers receive 26 weeks of paid maternity leave. Employees who have "
            "completed 90 days of service receive 2 weeks of paid paternity leave.",
            "Leave requests must be submitted through the HR portal at least 7 days in advance. Sick leave "
            "is exempt from the advance-notice rule.",
        ],
    ),
    (
        "Section 2: Expense Reimbursement",
        [
            "Expense claims must be submitted within 30 days of the expense date. Every claim needs the "
            "original receipt attached.",
            "Travel: Flights under 6 hours must be booked in economy class. Business class is allowed only "
            "when approved in advance by the Vice President of the employee's department.",
            "Meal allowance during domestic business travel is up to INR 1,500 per day. Receipts are "
            "required for every meal claimed.",
            "Approved reimbursements are paid in the payroll cycle that follows approval.",
        ],
    ),
    (
        "Section 3: Remote Work and IT Security",
        [
            "Remote work: Eligible employees may work from home up to 3 days per week with prior manager "
            "approval. Office attendance is required on all other working days.",
            "Company laptops must use full-disk encryption. A VPN must be used whenever a company laptop "
            "connects to a public network.",
            "Passwords must be changed every 90 days. Multi-factor authentication is mandatory for company "
            "email and the HR portal.",
            "A lost or stolen company device must be reported to the IT Service Desk within 2 hours of "
            "discovery.",
        ],
    ),
]


def build() -> Path:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Halcyon Components Pvt. Ltd. - Employee Handbook 2026", styles["Title"]),
        Spacer(1, 12),
        Paragraph("Fictional document created for testing the PDF Knowledge Assistant.", styles["Italic"]),
        PageBreak(),
    ]
    for idx, (heading, paragraphs) in enumerate(PAGES):
        story.append(Paragraph(heading, styles["Heading1"]))
        story.append(Spacer(1, 8))
        for text in paragraphs:
            story.append(Paragraph(text, styles["BodyText"]))
            story.append(Spacer(1, 8))
        if idx < len(PAGES) - 1:
            story.append(PageBreak())

    SimpleDocTemplate(str(OUT), pagesize=A4).build(story)
    return OUT


if __name__ == "__main__":
    print(build())
