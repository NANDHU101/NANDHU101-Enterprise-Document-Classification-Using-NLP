"""
Synthetic Enterprise Document Generator
Generates realistic, varied enterprise documents across 8 business categories:
1. Invoice
2. Purchase Order
3. Contract
4. Resume
5. Financial Report
6. Legal Document
7. Company Policy
8. Business Report

Generates 500+ documents per category (4,000+ total), saved to data/raw/<category>/
and compiled into data/dataset.csv. Also generates multi-format sample documents
(PDF, DOCX, TXT) in sample_documents/ for end-to-end testing.
"""

import os
import sys
import random
import datetime
from pathlib import Path
from typing import List, Dict, Tuple
import pandas as pd

# Ensure project root is in sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    RAW_DATA_DIR,
    DATASET_CSV_PATH,
    SAMPLE_DOCS_DIR,
    CATEGORIES,
    ensure_directories,
    setup_logger
)

logger = setup_logger("DatasetGenerator")

# ==============================================================================
# Domain Vocabularies & Templates for Realistic Variation
# ==============================================================================
COMPANIES = [
    "Apex Global Logistics Inc.", "Vanguard Software Solutions LLC", "Nexus Enterprise Technologies",
    "BlueStone Capital Partners", "OmniCorp International", "Horizon Health Systems",
    "Starlight Media Group", "Pinnacle Industrial Supplies", "Quantum Dynamics Corp.",
    "Acrobyte Cloud Systems", "Synergy Global Trading Ltd.", "Frontier Renewable Energies",
    "Evergreen Asset Management", "Atlas Manufacturing Co.", "Trident Maritime Logistics",
    "AeroTech Aerospace Industries", "Paramount Financial Advisors", "Summit Biotech Labs",
    "Crestline Retail Distribution", "Optima Communications Inc."
]

CITIES_STATES = [
    ("New York", "NY", "10001"), ("San Francisco", "CA", "94105"), ("Austin", "TX", "78701"),
    ("Seattle", "WA", "98101"), ("Chicago", "IL", "60601"), ("Boston", "MA", "02108"),
    ("Atlanta", "GA", "30303"), ("Denver", "CO", "80202"), ("Los Angeles", "CA", "90012"),
    ("Miami", "FL", "33101"), ("Dallas", "TX", "75201"), ("London", "UK", "EC1A 1BB"),
    ("Toronto", "ON", "M5H 2N2"), ("Singapore", "SG", "018981"), ("Sydney", "NSW", "2000")
]

FIRST_NAMES = ["Alexander", "Elena", "Marcus", "Sophia", "David", "Priya", "Carlos", "Amina", "Liam", "Chen", "Olivia", "James", "Fatima", "Dmitri", "Rachel", "Kavita", "Mateo", "Hannah", "Lucas", "Mei"]
LAST_NAMES = ["Sterling", "Vance", "Kovacs", "Patel", "Rodriguez", "Chen", "Dubois", "Nakamura", "O'Connor", "Al-Mansoor", "Novak", "Gupta", "Johansson", "Washington", "Moretti", "Sinclair", "Kim", "Thornton"]

PRODUCTS_SERVICES = [
    ("Enterprise Cloud Storage License (Tier 3)", 1250.00, "License"),
    ("Managed Cyber Security Audit & Penetration Testing", 8500.00, "Service"),
    ("Dedicated Server Rack Hosting 42U - Monthly", 3200.00, "Service"),
    ("High-Performance GPU Compute Instance Cluster", 14500.00, "Hardware"),
    ("Annual ERP Software Subscription & Support", 24000.00, "Subscription"),
    ("Data Warehouse ETL Migration Consulting", 11200.00, "Service"),
    ("Optical Fiber Transceivers 100Gbps QSFP28 (Pack of 10)", 1800.00, "Hardware"),
    ("Network Core Switch 48-Port PoE+ Layer 3", 4600.00, "Hardware"),
    ("DevOps CI/CD Automation Pipeline Architecture", 9500.00, "Consulting"),
    ("Workstation Desktops i9 64GB RAM (Lot of 5)", 7500.00, "Hardware"),
    ("AI Model Fine-tuning & Production Deployment", 18500.00, "Service"),
    ("Enterprise Identity & Access Management (IAM) Suite", 6800.00, "Software")
]

SKILLS_POOLS = {
    "tech": ["Python", "PyTorch", "TensorFlow", "FastAPI", "Docker", "Kubernetes", "AWS", "GCP", "SQL", "PostgreSQL", "React", "TypeScript", "CI/CD", "Scikit-Learn", "NLP", "Spark", "Microservices", "Git", "System Design"],
    "business": ["Strategic Planning", "Financial Modeling", "P&L Management", "Stakeholder Communication", "Risk Assessment", "Market Analysis", "Agile Leadership", "Cross-functional Coordination", "Budget Allocation", "KPI Tracking"],
    "legal": ["Contract Lifecycle Management", "Regulatory Compliance", "GDPR/CCPA Privacy", "Intellectual Property Licensing", "Due Diligence", "Litigation Risk Analysis", "Corporate Governance", "Arbitration Proceedings"]
}

UNIVERSITIES = [
    "Massachusetts Institute of Technology (MIT)", "Stanford University", "Carnegie Mellon University",
    "University of California, Berkeley", "Harvard Business School", "Columbia University",
    "Georgia Institute of Technology", "University of Cambridge", "National University of Singapore",
    "University of Texas at Austin", "University of Toronto", "ETH Zurich"
]

DEGREES = [
    "Bachelor of Science in Computer Science",
    "Master of Science in Artificial Intelligence and Machine Learning",
    "Bachelor of Business Administration (Finance & Operations)",
    "Master of Business Administration (MBA - Technology Management)",
    "Bachelor of Engineering in Information Technology",
    "Juris Doctor (JD) in Corporate Law & Intellectual Property",
    "Master of Science in Data Science and Advanced Analytics"
]


def random_date(start_year=2021, end_year=2026) -> datetime.date:
    """Generate a random date within a range."""
    start = datetime.date(start_year, 1, 1)
    end = datetime.date(end_year, 12, 31)
    delta = end - start
    return start + datetime.timedelta(days=random.randint(0, delta.days))


def random_person() -> Tuple[str, str]:
    """Generate random person name and email."""
    first = random.choice(FIRST_NAMES)
    last = random.choice(LAST_NAMES)
    name = f"{first} {last}"
    email = f"{first.lower()}.{last.lower()}@{random.choice(['enterprise.com', 'corporation.net', 'globaltech.org', 'solutions.io'])}"
    return name, email


def random_address() -> str:
    """Generate random corporate address."""
    street_no = random.randint(100, 9999)
    street_name = random.choice(["Market Street", "Technology Parkway", "Wall Street", "Innovation Boulevard", "Enterprise Way", "Lexington Avenue", "Silicon Drive"])
    city, state, zip_code = random.choice(CITIES_STATES)
    return f"{street_no} {street_name}, Suite {random.randint(100, 900)}, {city}, {state} {zip_code}"


# ==============================================================================
# Category Text Generators
# ==============================================================================
def generate_invoice_text(doc_idx: int) -> str:
    vendor = random.choice(COMPANIES)
    customer = random.choice([c for c in COMPANIES if c != vendor])
    inv_num = f"INV-{random.randint(2023, 2026)}-{random.randint(10000, 99999)}"
    po_ref = f"PO-REF-{random.randint(1000, 9999)}"
    inv_date = random_date(2023, 2026)
    due_date = inv_date + datetime.timedelta(days=random.choice([15, 30, 45, 60]))
    
    num_items = random.randint(2, 5)
    selected_items = random.sample(PRODUCTS_SERVICES, num_items)
    
    items_block = ""
    subtotal = 0.0
    for item_name, unit_price, item_type in selected_items:
        qty = random.randint(1, 10)
        line_total = qty * unit_price
        subtotal += line_total
        items_block += f"  - {item_name} | Qty: {qty} | Unit Price: ${unit_price:,.2f} | Line Total: ${line_total:,.2f}\n"
    
    tax_rate = random.choice([0.05, 0.08, 0.0825, 0.10])
    tax_amount = subtotal * tax_rate
    shipping_fee = random.choice([0.0, 150.0, 350.0, 500.0])
    total_amount = subtotal + tax_amount + shipping_fee
    
    payment_terms = random.choice(["Net 30 Days", "Net 45 Days", "Due on Receipt", "2/10 Net 30"])
    payment_method = random.choice(["ACH Wire Transfer", "SWIFT Electronic Transfer", "Corporate Credit Card", "Direct Bank Deposit"])
    bank_name = random.choice(["JPMorgan Chase Bank", "Bank of America Merrill Lynch", "Citibank N.A.", "Barclays Corporate Bank"])
    routing_no = f"{random.randint(100000000, 999999999)}"
    acct_no = f"****-****-{random.randint(1000, 9999)}"
    
    text = f"""COMMERCIAL INVOICE
================================================================================
INVOICE NUMBER: {inv_num}
INVOICE DATE: {inv_date.strftime('%B %d, %Y')}
PAYMENT DUE DATE: {due_date.strftime('%B %d, %Y')}
PURCHASE ORDER REFERENCE: {po_ref}
PAYMENT TERMS: {payment_terms}

VENDOR / BILLER:
{vendor}
Billing Address: {random_address()}
Tax ID / EIN: {random.randint(10, 99)}-{random.randint(1000000, 9999999)}
Contact: billing@{vendor.lower().replace(' ', '').replace('.', '')[:12]}.com | Tel: +1-{random.randint(200, 999)}-555-{random.randint(1000, 9999)}

BILLED TO / CUSTOMER:
{customer}
Billing Address: {random_address()}
Shipping Address: {random_address()}
Customer Account ID: CUST-{random.randint(10000, 99999)}

LINE ITEM BREAKDOWN:
--------------------------------------------------------------------------------
{items_block}--------------------------------------------------------------------------------
SUBTOTAL: ${subtotal:,.2f}
ESTIMATED TAX ({tax_rate*100:.2f}%): ${tax_amount:,.2f}
SHIPPING & HANDLING: ${shipping_fee:,.2f}
TOTAL AMOUNT DUE: ${total_amount:,.2f}
CURRENCY: USD ($)

REMITTANCE & PAYMENT INSTRUCTIONS:
Please remit payment in full via {payment_method}.
Financial Institution: {bank_name}
ABA / Routing Transit Number: {routing_no}
Account Number: {acct_no}
Swift Code / BIC: {vendor[:4].upper()}US33XXX

TERMS & CONDITIONS:
Interest of 1.5% per month will be assessed on past-due balances. For inquiries or discrepancies, contact our Accounts Receivable department within 10 business days of invoice receipt. Thank you for your business.
"""
    return text.strip()


def generate_purchase_order_text(doc_idx: int) -> str:
    buyer = random.choice(COMPANIES)
    supplier = random.choice([c for c in COMPANIES if c != buyer])
    po_num = f"PO-{random.randint(2023, 2026)}-{random.randint(10000, 99999)}"
    po_date = random_date(2023, 2026)
    delivery_date = po_date + datetime.timedelta(days=random.choice([14, 21, 30, 60]))
    buyer_agent, buyer_email = random_person()
    
    num_items = random.randint(2, 5)
    selected_items = random.sample(PRODUCTS_SERVICES, num_items)
    
    items_block = ""
    subtotal = 0.0
    for item_name, unit_price, item_type in selected_items:
        qty = random.randint(2, 20)
        line_total = qty * unit_price
        subtotal += line_total
        items_block += f"  * Item: {item_name} | Type: {item_type} | Order Qty: {qty} | Unit Rate: ${unit_price:,.2f} | Extended: ${line_total:,.2f}\n"
        
    tax = subtotal * 0.075
    shipping = random.choice([250.0, 450.0, 800.0])
    total_order = subtotal + tax + shipping
    
    shipping_method = random.choice(["FedEx Freight Priority", "UPS Worldwide Expedited", "DHL Global Forwarding", "Standard Ground Freight"])
    shipping_terms = random.choice(["FOB Destination", "FOB Origin / Freight Prepaid", "CIF Destination Port", "DDP Client Warehouse"])
    payment_terms = random.choice(["Net 45 Days from Acceptance", "Net 30 Days EOM", "Milestone Based Payment", "Letter of Credit"])
    
    text = f"""OFFICIAL PURCHASE ORDER
================================================================================
PURCHASE ORDER NO: {po_num}
DATE OF ISSUE: {po_date.strftime('%B %d, %Y')}
REQUIRED DELIVERY DATE: {delivery_date.strftime('%B %d, %Y')}
REQUISITION ID: REQ-{random.randint(10000, 99999)}
STATUS: APPROVED & COMMITTED

ISSUING BUYER / CLIENT:
{buyer}
Corporate Procurement Division
Address: {random_address()}
Procurement Officer: {buyer_agent} ({buyer_email})

VENDOR / SUPPLIER DETAILS:
{supplier}
Commercial Sales & Fulfillment
Address: {random_address()}
Vendor Code: VEN-{random.randint(1000, 9999)}

SHIPPING & DELIVERY INSTRUCTIONS:
Ship To Destination: {buyer} Logistics Facility, {random_address()}
Shipping Carrier: {shipping_method}
Incoterms / Shipping Terms: {shipping_terms}
Packaging: Palletized & Weatherproof Shrink-Wrapped

ORDERED ITEMS & SPECIFICATIONS:
--------------------------------------------------------------------------------
{items_block}--------------------------------------------------------------------------------
MERCHANDISE TOTAL: ${subtotal:,.2f}
ESTIMATED TAX & SURCHARGES: ${tax:,.2f}
ESTIMATED FREIGHT & HANDLING: ${shipping:,.2f}
TOTAL CONTRACTED VALUE: ${total_order:,.2f}

PROCUREMENT TERMS AND AUTHORIZATION:
1. Vendor agrees to supply goods/services strictly according to the stated specifications and delivery schedule.
2. Invoices referencing this Purchase Order Number ({po_num}) must be submitted immediately upon shipment.
3. Defective, non-conforming, or late deliveries are subject to return at supplier expense and potential liquidated damages.
4. Payment Terms: {payment_terms}.

AUTHORIZED SIGNATURE:
Procurement Director: {buyer_agent}
Electronic Signature Verification ID: {hex(random.randint(0x10000000, 0xFFFFFFFF)).upper()}
Date Authorized: {po_date.strftime('%Y-%m-%d')}
"""
    return text.strip()


def generate_contract_text(doc_idx: int) -> str:
    company_a = random.choice(COMPANIES)
    company_b = random.choice([c for c in COMPANIES if c != company_a])
    effective_date = random_date(2022, 2025)
    duration_months = random.choice([12, 24, 36, 48, 60])
    contract_id = f"AGR-{random.randint(2022, 2026)}-{random.randint(1000, 9999)}"
    contract_title = random.choice([
        "MASTER SERVICES AGREEMENT (MSA)",
        "ENTERPRISE SOFTWARE LICENSE AND SUPPORT AGREEMENT",
        "STRATEGIC VENDOR PARTNERSHIP AGREEMENT",
        "NON-DISCLOSURE AND PROPRIETARY INFORMATION CONTRACT",
        "PROFESSIONAL CONSULTING AND DELIVERABLES AGREEMENT",
        "CLOUD INFRASTRUCTURE SERVICE LEVEL AGREEMENT"
    ])
    
    rep_a, email_a = random_person()
    rep_b, email_b = random_person()
    governing_jurisdiction = random.choice(["State of New York", "State of Delaware", "State of California", "State of Texas", "England and Wales"])
    contract_val = random.choice([120000, 250000, 500000, 1200000, 3500000])
    
    text = f"""{contract_title}
================================================================================
CONTRACT IDENTIFIER: {contract_id}
EFFECTIVE DATE: {effective_date.strftime('%B %d, %Y')}
EXPIRATION DATE: {(effective_date + datetime.timedelta(days=duration_months*30)).strftime('%B %d, %Y')}

THIS AGREEMENT is entered into as of the Effective Date by and between:
1. PARTY A / CLIENT: {company_a}, having its principal place of business at {random_address()} ("Client"), and
2. PARTY B / SERVICE PROVIDER: {company_b}, having its principal office at {random_address()} ("Provider").

RECITALS:
WHEREAS, Client desires to retain Provider to furnish enterprise technical services and intellectual deliverables, and Provider possesses the requisite expertise, personnel, and facilities to perform such obligations;

NOW, THEREFORE, in consideration of the mutual covenants contained herein, the parties agree as follows:

SECTION 1. SCOPE OF SERVICES & DELIVERABLES
Provider shall render professional technical execution, architecture, and deployment services as outlined in subsequent Statements of Work (SOW). All work product shall comply with strict industry standards and benchmarks.

SECTION 2. COMPENSATION AND PAYMENT TERMS
Client agrees to pay Provider a total contract baseline fee of ${contract_val:,.2f} payable in quarterly disbursements upon milestone verification. Invoices are payable within thirty (30) calendar days of formal acceptance.

SECTION 3. CONFIDENTIALITY AND PROPRIETARY RIGHTS
Both parties acknowledge that in the course of performance, they may receive confidential and proprietary trade secret information. Each party covenants to hold such information in strict confidence and not disclose it to unauthorized third parties for a period of five (5) years following termination.

SECTION 4. INTELLECTUAL PROPERTY INDEMNIFICATION
All custom deliverables created exclusively for Client under this Agreement shall constitute "work made for hire" and become Client's exclusive property upon full payment. Provider warrants that deliverables do not infringe any third-party patents, copyrights, or trade secrets.

SECTION 5. LIMITATION OF LIABILITY
Except for breaches of Section 3 (Confidentiality) or indemnification obligations, neither party's aggregate liability arising under this Agreement shall exceed the total fees paid under this Agreement during the preceding twelve (12) months.

SECTION 6. TERMINATION
Either party may terminate this Agreement for material breach upon thirty (30) days prior written notice if such breach remains uncured. In the event of bankruptcy or insolvency, termination is immediate.

SECTION 7. GOVERNING LAW AND DISPUTE RESOLUTION
This Agreement shall be governed by, construed, and enforced in accordance with the substantive laws of the {governing_jurisdiction}, without regard to conflict of law principles. Any unresolved disputes shall be submitted to binding arbitration under the rules of the American Arbitration Association (AAA).

IN WITNESS WHEREOF, the authorized representatives of the parties have executed this Agreement.

FOR: {company_a}
Signature: /s/ {rep_a}
Name: {rep_a} | Title: Chief Executive Officer / Vice President
Date: {effective_date.strftime('%Y-%m-%d')}

FOR: {company_b}
Signature: /s/ {rep_b}
Name: {rep_b} | Title: Managing Director / General Counsel
Date: {effective_date.strftime('%Y-%m-%d')}
"""
    return text.strip()


def generate_resume_text(doc_idx: int) -> str:
    name, email = random_person()
    phone = f"+1 ({random.randint(200, 999)}) {random.randint(200, 999)}-{random.randint(1000, 9999)}"
    city, state, zip_code = random.choice(CITIES_STATES)
    linkedin = f"linkedin.com/in/{name.lower().replace(' ', '-')}-{random.randint(100, 999)}"
    github = f"github.com/{name.lower().replace(' ', '')}"
    
    target_role = random.choice([
        "Senior Machine Learning Engineer & NLP Specialist",
        "Lead Enterprise Solutions Architect",
        "Principal Full Stack Cloud Developer",
        "Data Science & Analytics Lead",
        "Senior DevOps & Site Reliability Engineer",
        "Corporate Financial & Quantitative Analyst",
        "Enterprise Cybersecurity Architect"
    ])
    
    skills = random.sample(SKILLS_POOLS["tech"], 7) + random.sample(SKILLS_POOLS["business"], 3)
    skills_str = ", ".join(skills)
    
    grad_year_1 = random.randint(2012, 2018)
    grad_year_2 = grad_year_1 + random.randint(2, 3)
    uni_1 = random.choice(UNIVERSITIES)
    uni_2 = random.choice([u for u in UNIVERSITIES if u != uni_1])
    
    comp_1 = random.choice(COMPANIES)
    comp_2 = random.choice([c for c in COMPANIES if c != comp_1])
    comp_3 = random.choice([c for c in COMPANIES if c not in (comp_1, comp_2)])
    
    text = f"""CURRICULUM VITAE / RESUME
================================================================================
{name.upper()}
{city}, {state} | Phone: {phone} | Email: {email}
LinkedIn: {linkedin} | GitHub: {github} | Portfolio: {name.lower().replace(' ', '')}dev.io

PROFESSIONAL SUMMARY:
Results-driven {target_role} with over {random.randint(6, 14)} years of experience architecting large-scale distributed systems, machine learning pipelines, and cloud-native infrastructure. Proven track record of optimizing system throughput, reducing latency, and delivering multi-million-dollar software initiatives.

CORE TECHNICAL COMPETENCIES:
* Languages & Frameworks: {skills_str}
* Tools & Infrastructure: Docker, Kubernetes, Terraform, Helm, Prometheus, Grafana, PostgreSQL, Redis, Apache Kafka
* Methodologies: Agile/Scrum, Test-Driven Development (TDD), CI/CD, MLOps, Zero-Trust Architecture

PROFESSIONAL WORK EXPERIENCE:

{comp_1} — {city}, {state}
Position: Lead / Staff {target_role.split('&')[0].strip()} (2021 – Present)
- Architected enterprise-grade microservices handling {random.randint(10, 80)}M daily requests with 99.99% uptime.
- Spearheaded the design and deployment of automated end-to-end NLP and data processing pipelines, reducing operational latency by {random.randint(25, 60)}%.
- Mentored a cross-functional engineering team of {random.randint(8, 18)} developers and championed best practices in code quality and automated testing.
- Partnered with executive leadership to define technical roadmaps, quarterly OKRs, and system scalability goals.

{comp_2} — Remote / Hybrid
Position: Senior Software / Data Engineer ({grad_year_2 + 2} – 2021)
- Built high-throughput ETL data streaming pipelines utilizing Apache Spark, Kafka, and Python to ingest 5TB+ daily telemetry.
- Implemented automated monitoring, alerting, and automated rollback strategies using Prometheus and Kubernetes.
- Improved database indexing and caching layers, cutting average API response times from 450ms to 65ms.

{comp_3} — {city}, {state}
Position: Software Engineer ({grad_year_2} – {grad_year_2 + 2})
- Developed customer-facing REST APIs and reactive web interfaces using modern frameworks.
- Authored comprehensive unit and integration test suites, increasing code coverage from 62% to 94%.

EDUCATION:
- {random.choice(DEGREES)} | {uni_2} (Class of {grad_year_2})
- {random.choice(DEGREES)} | {uni_1} (Class of {grad_year_1})

CERTIFICATIONS & HONORS:
- AWS Certified Solutions Architect – Professional (SAP-C02)
- Certified Kubernetes Administrator (CKA) - Cloud Native Computing Foundation
- First Place Winner: Enterprise Hackathon {random.randint(2020, 2024)}
- Published Co-author: "Scalable Text Classification for Enterprise Document Pipelines"
"""
    return text.strip()


def generate_financial_report_text(doc_idx: int) -> str:
    company = random.choice(COMPANIES)
    fiscal_quarter = random.choice(["Q1", "Q2", "Q3", "Q4"])
    fiscal_year = random.randint(2022, 2025)
    report_date = random_date(2023, 2026)
    
    revenue = random.uniform(80.0, 450.0) # In Millions USD
    cogs = revenue * random.uniform(0.35, 0.55)
    gross_profit = revenue - cogs
    gross_margin = (gross_profit / revenue) * 100
    
    opex = revenue * random.uniform(0.20, 0.35)
    ebitda = gross_profit - opex
    ebitda_margin = (ebitda / revenue) * 100
    net_income = ebitda * random.uniform(0.70, 0.85)
    
    assets_current = random.uniform(120.0, 300.0)
    assets_noncurrent = random.uniform(250.0, 600.0)
    total_assets = assets_current + assets_noncurrent
    
    liabilities_current = random.uniform(40.0, 110.0)
    liabilities_longterm = random.uniform(100.0, 280.0)
    total_liabilities = liabilities_current + liabilities_longterm
    equity = total_assets - total_liabilities
    
    cfo_name, cfo_email = random_person()
    
    text = f"""QUARTERLY FINANCIAL PERFORMANCE REPORT & BALANCE SHEET
================================================================================
COMPANY: {company}
REPORTING PERIOD: {fiscal_quarter} Fiscal Year {fiscal_year} (Ended {report_date.strftime('%B %d, %Y')})
AUDIT STATUS: Fully Audited Condensed Financial Statements
CURRENCY: USD in Millions ($M)

1. EXECUTIVE FINANCIAL SUMMARY & HIGHLIGHTS
During {fiscal_quarter} FY{fiscal_year}, {company} demonstrated robust fiscal discipline and top-line expansion. Total consolidated revenue reached ${revenue:,.2f}M, reflecting a {random.uniform(8.5, 24.0):.1f}% year-over-year growth compared to the corresponding period. Operating leverage improved as recurring software revenue expanded across core market segments.

2. CONSOLIDATED STATEMENT OF OPERATIONS (INCOME STATEMENT)
--------------------------------------------------------------------------------
Revenue (Gross Sales & Recurring Subscriptions):    ${revenue:,.2f}M
Cost of Goods Sold (COGS) & Hosting:               (${cogs:,.2f}M)
--------------------------------------------------------------------------------
GROSS PROFIT:                                      ${gross_profit:,.2f}M  (Gross Margin: {gross_margin:.1f}%)

OPERATING EXPENSES (OPEX):
  - Research & Product Development (R&D):           ${opex * 0.45:,.2f}M
  - Sales & Marketing (S&M):                        ${opex * 0.35:,.2f}M
  - General & Administrative (G&A):                 ${opex * 0.20:,.2f}M
Total Operating Expenses:                          (${opex:,.2f}M)
--------------------------------------------------------------------------------
OPERATING INCOME / EBITDA:                         ${ebitda:,.2f}M  (EBITDA Margin: {ebitda_margin:.1f}%)
Provision for Corporate Income Taxes:              (${ebitda * 0.18:,.2f}M)
--------------------------------------------------------------------------------
NET PROFIT / NET INCOME:                           ${net_income:,.2f}M
DILUTED EARNINGS PER SHARE (EPS):                  ${random.uniform(1.20, 4.80):.2f}

3. CONSOLIDATED BALANCE SHEET SUMMARY
ASSETS:
  - Cash and Cash Equivalents:                      ${assets_current * 0.40:,.2f}M
  - Accounts Receivable (Net of Allowances):        ${assets_current * 0.35:,.2f}M
  - Short-Term Liquid Marketable Securities:        ${assets_current * 0.25:,.2f}M
Total Current Assets:                               ${assets_current:,.2f}M
Property, Plant & Equipment, Goodwill, IP:          ${assets_noncurrent:,.2f}M
TOTAL CONSOLIDATED ASSETS:                          ${total_assets:,.2f}M

LIABILITIES & SHAREHOLDERS' EQUITY:
  - Accounts Payable & Accrued Liabilities:         ${liabilities_current:,.2f}M
  - Long-Term Senior Secured Debt Notes:            ${liabilities_longterm:,.2f}M
TOTAL LIABILITIES:                                  ${total_liabilities:,.2f}M
TOTAL SHAREHOLDERS' EQUITY:                         ${equity:,.2f}M
TOTAL LIABILITIES AND EQUITY:                       ${total_assets:,.2f}M

4. CASH FLOW & CAPITAL EXPENDITURE
Operating Cash Flow for the period stood at ${ebitda * 0.88:,.2f}M. Free Cash Flow (FCF) reached ${ebitda * 0.65:,.2f}M after accounting for capital expenditures of ${ebitda * 0.23:,.2f}M. The liquidity posture remains highly resilient with zero covenant breaches.

MANAGEMENT DISCUSSION & SIGN-OFF:
Chief Financial Officer: {cfo_name} ({cfo_email})
Date of Filing: {report_date.strftime('%Y-%m-%d')}
"""
    return text.strip()


def generate_legal_document_text(doc_idx: int) -> str:
    company_plaintiff = random.choice(COMPANIES)
    company_defendant = random.choice([c for c in COMPANIES if c != company_plaintiff])
    case_num = f"CIV-{random.randint(2021, 2025)}-{random.randint(10000, 99999)}"
    court_district = random.choice([
        "UNITED STATES DISTRICT COURT FOR THE SOUTHERN DISTRICT OF NEW YORK",
        "UNITED STATES DISTRICT COURT FOR THE NORTHERN DISTRICT OF CALIFORNIA",
        "DELAWARE COURT OF CHANCERY - COMMERCIAL DIVISION",
        "UNITED STATES DISTRICT COURT FOR THE WESTERN DISTRICT OF TEXAS",
        "HIGH COURT OF JUSTICE - BUSINESS AND PROPERTY COURTS (ENGLAND & WALES)"
    ])
    attorney_name, attorney_email = random_person()
    filing_date = random_date(2022, 2026)
    
    text = f"""IN THE {court_district}
================================================================================
CASE ACTION NO: {case_num}

{company_plaintiff.upper()},
    Plaintiff,
v.
{company_defendant.upper()},
    Defendant.

LEGAL NOTICE AND COMPLAINT FOR INJUNCTIVE RELIEF AND DAMAGES
--------------------------------------------------------------------------------
FILING DATE: {filing_date.strftime('%B %d, %Y')}
MATTER: PATENT INFRINGEMENT, BREACH OF CONTRACT, AND MISAPPROPRIATION OF TRADE SECRETS

COMES NOW the Plaintiff, {company_plaintiff}, by and through its undersigned counsel of record, and for its formal causes of action against Defendant, {company_defendant}, respectfully alleges and states as follows:

JURISDICTION AND VENUE:
1. This Court has subject-matter jurisdiction over this action pursuant to 28 U.S.C. §§ 1331 and 1338(a) because this action arises under the laws of the United States.
2. Venue is proper in this judicial district pursuant to 28 U.S.C. § 1391 and § 1400(b) because Defendant conducts substantial business, committed tortious acts, and maintains facilities within this district.

STATEMENT OF FACTUAL ALLEGATIONS:
3. Plaintiff is the rightful and registered owner of proprietary algorithms, architectural source code, and statutory patent assets governing distributed enterprise processing.
4. Defendant unlawfully accessed, reproduced, and incorporated Plaintiff's proprietary trade secrets into its competing commercial software platform without license, consent, or authorization.
5. Despite formal Cease-and-Desist Demands served on {filing_date - datetime.timedelta(days=45)}, Defendant persisted in commercial exploitation, causing direct and irreparable harm to Plaintiff's goodwill and customer relationships.

CAUSES OF ACTION & CLAIMS:
COUNT I: Statutory Misappropriation of Trade Secrets (Defend Trade Secrets Act, 18 U.S.C. § 1836).
COUNT II: Material Breach of Non-Disclosure and Licensing Covenants.
COUNT III: Unfair Competition and Deceptive Trade Practices.

PRAYER FOR RELIEF:
WHEREFORE, Plaintiff prays for judgment against Defendant as follows:
A. Preliminary and permanent injunctive relief enjoining Defendant, its officers, agents, and affiliates from utilizing Plaintiff's proprietary property;
B. An award of compensatory damages in an amount to be determined at trial, but not less than ${random.choice([5, 12, 25, 50])},000,000.00;
C. Treble damages for willful and malicious misappropriation;
D. Reasonable attorneys' fees, expert witness costs, and pre-judgment interest;
E. Such other and further relief as the Court deems equitable and just.

DEMAND FOR JURY TRIAL:
Plaintiff hereby demands a trial by jury on all issues so triable.

Respectfully submitted,
LAW OFFICES OF {attorney_name.split()[-1].upper()} & ASSOCIATES LLP
Counsel for Plaintiff {company_plaintiff}
Lead Attorney: {attorney_name} (Bar No. {random.randint(100000, 999999)})
Address: {random_address()} | Email: {attorney_email}
"""
    return text.strip()


def generate_company_policy_text(doc_idx: int) -> str:
    company = random.choice(COMPANIES)
    policy_num = f"POL-CORP-{random.randint(100, 999)}-V{random.randint(1, 5)}.0"
    eff_date = random_date(2022, 2025)
    review_date = eff_date + datetime.timedelta(days=365)
    
    policy_topic = random.choice([
        ("ENTERPRISE INFORMATION SECURITY & ACCEPTABLE USE POLICY", "IT Security & Risk Governance", "All employees, contractors, and third-party vendors accessing enterprise systems"),
        ("REMOTE WORK, HYBRID ATTENDANCE, AND TELECOMMUTING POLICY", "Human Resources & Talent Operations", "All full-time and part-time staff across corporate locations"),
        ("WHISTLEBLOWER PROTECTION AND ETHICAL CONDUCT POLICY", "Corporate Compliance & Legal Affairs", "All global personnel, board directors, and affiliated contractors"),
        ("DATA PRIVACY, RETENTION, AND GDPR/CCPA COMPLIANCE POLICY", "Data Governance & Chief Privacy Office", "Custodians and processors of customer and employee sensitive data"),
        ("TRAVEL, ENTERTAINMENT, AND CORPORATE EXPENSE REIMBURSEMENT POLICY", "Finance & Internal Audit", "All staff incurring authorized travel and business expenditures"),
        ("DIVERSITY, EQUALITY, INCLUSION, AND ANTI-HARASSMENT POLICY", "Human Resources & People Culture", "All company personnel across all global divisions")
    ])
    
    title, owner_dept, scope = policy_topic
    approver, approver_email = random_person()
    
    text = f"""{company.upper()} — OFFICIAL CORPORATE POLICY
================================================================================
POLICY TITLE: {title}
POLICY REFERENCE NUMBER: {policy_num}
GOVERNING DEPARTMENT: {owner_dept}
EFFECTIVE DATE: {eff_date.strftime('%B %d, %Y')}
MANDATORY ANNUAL REVIEW DATE: {review_date.strftime('%B %d, %Y')}
TARGET SCOPE & APPLICABILITY: {scope}

1. PURPOSE AND INTENT
This policy establishes mandatory operational guidelines, compliance standards, and ethical boundaries for {company}. The primary objective is to safeguard organizational assets, maintain data integrity, protect stakeholder confidentiality, and comply with all applicable statutory regulations.

2. POLICY STATEMENTS & OBLIGATIONS
2.1 System Access and Authentication:
All staff members must utilize corporate Multi-Factor Authentication (MFA) and approved single sign-on credentials. Passwords must meet minimum complexity guidelines and must not be shared or stored in plaintext.

2.2 Data Handling and Confidentiality:
Enterprise data classified as 'Confidential' or 'Restricted' must be stored strictly within encrypted storage repositories and shared only via authorized access channels. Storing company confidential information on personal unsecured hardware is strictly forbidden.

2.3 Professional Conduct and Integrity:
Employees are expected to execute their responsibilities with utmost transparency, objectivity, and compliance with anti-bribery regulations, fair labor practices, and non-discrimination mandates.

3. EXCEPTION HANDLING PROCESS
Exceptions to this policy require written submission to the {owner_dept} with documented risk mitigation rationale. All approved waivers shall be logged and expire after 180 days unless re-certified.

4. COMPLIANCE AUDITING AND ENFORCEMENT
Internal Audit and Compliance shall perform periodic random audits to evaluate adherence. Non-compliance with the directives of this policy constitutes a serious violation and may result in disciplinary action up to and including termination of employment and legal prosecution.

5. INCIDENT REPORTING & WHISTLEBLOWER PROTECTION
Any observed or suspected violation of this policy should be reported promptly to compliance@{company.lower().replace(' ', '').replace('.', '')[:10]}.org or through the anonymous enterprise hotline at 1-800-555-ETHICS. Retaliation against whistleblowers is strictly prohibited.

DOCUMENT APPROVAL AND CONTROL:
Authorized By: {approver}
Title: Vice President of {owner_dept.split('&')[0].strip()}
Signature Verification: APPROVED_V{random.randint(100, 999)}
"""
    return text.strip()


def generate_business_report_text(doc_idx: int) -> str:
    company = random.choice(COMPANIES)
    author, author_email = random_person()
    report_date = random_date(2023, 2026)
    report_id = f"REP-BIZ-{random.randint(2023, 2026)}-{random.randint(1000, 9999)}"
    
    topic = random.choice([
        ("ANNUAL ENTERPRISE MARKET ANALYSIS & COMPETITIVE STRATEGY", "Market Expansion & Product Positioning"),
        ("OPERATIONAL EXCELLENCE & SUPPLY CHAIN OPTIMIZATION REPORT", "Procurement, Vendor Logistics & Efficiency"),
        ("CUSTOMER EXPERIENCE & DIGITAL TRANSFORMATION STRATEGY", "User Retention, CSAT & Omnichannel Scaling"),
        ("ENTERPRISE AI ADOPTION & PRODUCTIVITY BENCHMARK REPORT", "Technology Innovation & Automation Roadmap"),
        ("GLOBAL SALES PERFORMANCE & REGIONAL REVENUE FORECAST", "Commercial Pipeline & Sales Velocity")
    ])
    title, theme = topic
    
    growth_rate = random.uniform(14.0, 38.0)
    market_share = random.uniform(18.0, 42.0)
    churn_reduction = random.uniform(3.5, 12.0)
    cost_savings = random.uniform(2.5, 15.0)
    
    text = f"""STRATEGIC BUSINESS ANALYSIS & EXECUTIVE REPORT
================================================================================
REPORT TITLE: {title}
DOCUMENT ID: {report_id}
AUTHOR / PREPARED BY: {author} ({author_email})
ORGANIZATION: {company} — Strategic Planning Division
DATE: {report_date.strftime('%B %d, %Y')}
DISTRIBUTION: Executive Committee & Board of Directors

1. EXECUTIVE SUMMARY
This report delivers an exhaustive evaluation of {company}'s strategic initiatives and operational performance across the current operating cycle. Focused on {theme}, our analytical findings demonstrate steady market expansion, improved customer retention, and substantial gains in capital efficiency.

2. STRATEGIC BUSINESS OBJECTIVES & KEY RESULTS (OKRs)
* Objective 1: Accelerate international expansion across EMEA and APAC regions. Target: {growth_rate:.1f}% year-over-year revenue expansion. Status: ON TRACK.
* Objective 2: Optimize operational supply chains and vendor contracts to capture ${cost_savings:.1f}M in annual recurring operational savings. Status: ACHIEVED.
* Objective 3: Elevate enterprise client retention and lower quarterly customer churn by {churn_reduction:.1f}%. Status: EXCEEDED.

3. MARKET AND COMPETITIVE BENCHMARKING
Our analysis indicates an expanding Total Addressable Market (TAM) growing at a Compound Annual Growth Rate (CAGR) of {random.uniform(9.0, 18.0):.1f}%. {company} currently holds an estimated {market_share:.1f}% market share in core vertical segments. Primary differentiators include proprietary automated NLP workflows, superior SLA guarantees, and enterprise-grade security protocols.

4. OPERATIONAL PERFORMANCE & KPI SCORECARD
--------------------------------------------------------------------------------
Key Performance Indicator (KPI)           Target          Actual        Variance
--------------------------------------------------------------------------------
Net Promoter Score (NPS)                  >= 65           72            +7 pts
Customer Acquisition Cost (CAC)           < $4,500        $3,850        -14.4%
Annual Recurring Revenue (ARR) Growth     +20.0%          +{growth_rate:.1f}%        +{growth_rate-20.0:.1f}%
System Reliability Uptime                 99.95%          99.99%        +0.04%
Employee Engagement Index                 >= 80%          86%           +6 pts
--------------------------------------------------------------------------------

5. RISK ASSESSMENT AND MITIGATION MATRIX
- Macroeconomic Inflationary Headwinds: Hedged through long-term supplier indexation and dynamic pricing models.
- Cybersecurity and Compliance Surface: Addressed via automated zero-trust auditing and automated threat detection.
- Talent Retention in High-Tech Functions: Addressed through competitive compensation bands and internal upskilling tracks.

6. STRATEGIC RECOMMENDATIONS & NEXT STEPS
1. Reallocate 15% of discretionary capital expenditures to automated cloud intelligence and NLP infrastructure.
2. Form strategic partnerships with regional system integrators to penetrate emerging EMEA markets.
3. Establish a permanent cross-functional Center of Excellence for continuous operational process mining.

CONCLUSION:
{company} remains exceptionally well-positioned to maintain sustained leadership and compound shareholder value.
"""
    return text.strip()


# Generator Dispatch Table
GENERATORS = {
    "invoice": generate_invoice_text,
    "purchase_order": generate_purchase_order_text,
    "contract": generate_contract_text,
    "resume": generate_resume_text,
    "financial_report": generate_financial_report_text,
    "legal_document": generate_legal_document_text,
    "company_policy": generate_company_policy_text,
    "business_report": generate_business_report_text,
}


# ==============================================================================
# Sample Document Generation (PDF, DOCX, TXT)
# ==============================================================================
def create_sample_pdf(text: str, output_path: Path, title: str) -> None:
    """Generate a clean formatted sample PDF file using ReportLab."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors

        output_path.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )
        styles = getSampleStyleSheet()
        story = []

        title_style = ParagraphStyle(
            'DocTitle',
            parent=styles['Heading1'],
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#1E3A8A"),
            spaceAfter=12
        )
        body_style = ParagraphStyle(
            'DocBody',
            parent=styles['Code'],
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#1F2937")
        )

        story.append(Paragraph(title, title_style))
        story.append(Spacer(1, 8))
        story.append(Preformatted(text, body_style))
        doc.build(story)
    except Exception as e:
        logger.warning(f"Could not build PDF with reportlab ({e}). Saving as TXT backup.")
        with open(output_path.with_suffix(".txt"), "w", encoding="utf-8") as f:
            f.write(text)


def create_sample_docx(text: str, output_path: Path, title: str) -> None:
    """Generate a clean formatted sample DOCX file using python-docx."""
    try:
        import docx
        output_path.parent.mkdir(parents=True, exist_ok=True)
        doc = docx.Document()
        doc.add_heading(title, level=1)
        doc.add_paragraph(text)
        doc.save(str(output_path))
    except Exception as e:
        logger.warning(f"Could not build DOCX with python-docx ({e}). Saving as TXT backup.")
        with open(output_path.with_suffix(".txt"), "w", encoding="utf-8") as f:
            f.write(text)


def generate_sample_documents() -> None:
    """Generate multi-format test documents (PDF, DOCX, TXT) for testing uploads."""
    SAMPLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Generating sample testing documents (PDF, DOCX, TXT)...")

    for cat in CATEGORIES:
        gen_fn = GENERATORS[cat]
        doc_text = gen_fn(9999)

        # 1. PDF sample
        pdf_path = SAMPLE_DOCS_DIR / f"sample_{cat}.pdf"
        create_sample_pdf(doc_text, pdf_path, f"Sample {cat.replace('_', ' ').title()}")

        # 2. DOCX sample
        docx_path = SAMPLE_DOCS_DIR / f"sample_{cat}.docx"
        create_sample_docx(doc_text, docx_path, f"Sample {cat.replace('_', ' ').title()}")

        # 3. TXT sample
        txt_path = SAMPLE_DOCS_DIR / f"sample_{cat}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(doc_text)

    logger.info(f"Sample documents successfully created in: {SAMPLE_DOCS_DIR}")


# ==============================================================================
# Main Dataset Generation Routine
# ==============================================================================
def generate_dataset(docs_per_category: int = 500, random_seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic dataset for all categories and save to data/raw/ and data/dataset.csv.
    """
    random.seed(random_seed)
    ensure_directories()

    logger.info(f"Starting synthetic dataset generation: {len(CATEGORIES)} categories x {docs_per_category} docs = {len(CATEGORIES) * docs_per_category} total documents.")

    records = []
    global_id = 1

    for cat in CATEGORIES:
        gen_fn = GENERATORS[cat]
        cat_dir = RAW_DATA_DIR / cat
        cat_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Generating {docs_per_category} documents for category: '{cat}'...")
        for i in range(1, docs_per_category + 1):
            doc_text = gen_fn(i)
            filename = f"{cat}_{i:04d}.txt"
            filepath = cat_dir / filename

            # Save individual raw document file
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(doc_text)

            records.append({
                "document_id": global_id,
                "category": cat,
                "filename": filename,
                "text": doc_text
            })
            global_id += 1

    df = pd.DataFrame(records)
    DATASET_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_CSV_PATH, index=False, encoding="utf-8")

    logger.info(f"Dataset generation complete! Saved {len(df)} records to: {DATASET_CSV_PATH}")

    # Generate sample documents for UI & integration testing
    generate_sample_documents()

    return df


if __name__ == "__main__":
    generate_dataset(docs_per_category=500, random_seed=42)
