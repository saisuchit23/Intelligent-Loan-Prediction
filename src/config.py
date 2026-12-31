"""
src/config.py

Centralised configuration for the Loan Approval Prediction System.
Keeping every path, constant, and hyperparameter here means nothing
is hard-coded inside data_preprocessing.py, train.py, evaluate.py,
predict.py, or app.py.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all relative to the project root, so every command works no matter
# where the project folder is cloned to, as long as it is run from the root)
# --------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_PATH: Path = Path(
    os.environ.get("LOAN_DATA_PATH", str(DATA_DIR / "raw" / "loan_prediction.csv"))
)
CLEANED_DATA_PATH: Path = DATA_DIR / "processed" / "loan_prediction_cleaned.csv"

# Official Underwriting Benchmark Verification Sources (verified November 2026)
BENCHMARK_VERIFICATION_DATE: str = "November 2026"
BENCHMARK_SOURCES: list[str] = [
    "Reserve Bank of India (RBI) Master Directions – External Benchmark Based Lending Rates (EBLR) & Priority Sector Lending (PSL)",
    "State Bank of India (SBI) Retail Lending Rate Schedules (EBLR / RLLR / MCLR)",
    "TransUnion CIBIL Underwriting Standards & Score Tier Documentation",
]
BENCHMARK_DISCLAIMER: str = (
    "Interest rates, CIBIL thresholds, turnaround times, and document requirements are indicative banking "
    "industry benchmarks verified against official regulatory and public lender disclosures as of November 2026. "
    "Actual terms, fees, and requirements vary across lenders and depend on individual risk appraisal."
)

MODELS_DIR: Path = BASE_DIR / "models"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model_pipeline.joblib"
BEST_MODEL_META_PATH: Path = MODELS_DIR / "best_model_metadata.json"
BEST_MODEL_SHA256_PATH: Path = MODELS_DIR / "best_model_pipeline.sha256"
SHAP_ARTIFACTS_PATH: Path = MODELS_DIR / "shap_artifacts.joblib"

REPORTS_DIR: Path = BASE_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_DIR: Path = REPORTS_DIR / "metrics"
MODEL_COMPARISON_CSV: Path = REPORTS_DIR / "model_comparison.csv"
FAIRNESS_CSV: Path = REPORTS_DIR / "fairness_metrics.csv"
FAIRNESS_JSON: Path = REPORTS_DIR / "fairness_report.json"

# --------------------------------------------------------------------------
# Reproducibility, Search, Calibration, Cost-Based Threshold & Fairness
# --------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
RANDOMIZED_SEARCH_N_ITER: int = int(os.environ.get("RANDOMIZED_SEARCH_N_ITER", "20"))

# Probability calibration ("sigmoid" = Platt scaling, "isotonic" = isotonic regression)
CALIBRATION_METHOD: str = os.environ.get("CALIBRATION_METHOD", "sigmoid")
CALIBRATION_CV_FOLDS: int = 3

# Configurable misclassification costs for threshold optimization on calibrated P(Eligible)
# Default (class 0 = Not Eligible / Default): approving a bad loan (FP) costs more than
# rejecting a good loan (FN). Override via COST_FALSE_APPROVAL / COST_FALSE_REJECTION env vars.
COST_FALSE_APPROVAL: float = float(os.environ.get("COST_FALSE_APPROVAL", "2.0"))
COST_FALSE_REJECTION: float = float(os.environ.get("COST_FALSE_REJECTION", "1.0"))

# SHAP background sample cap (keeps inference fast on large credit datasets)
SHAP_BACKGROUND_SIZE: int = 100
SHAP_TOP_K: int = 8

# Protected attributes audited for fairness in reports/
FAIRNESS_ATTRIBUTES: list[str] = ["Gender", "Married"]

# --------------------------------------------------------------------------
# Loan Types and domain-specific underwriting parameters
# --------------------------------------------------------------------------
LOAN_TYPES = [
    "Home Loan",
    "Personal Loan",
    "Vehicle Loan",
    "Education Loan",
    "Agricultural Loan",
    "Business/MSME Loan",
]

LOAN_TYPE_CONFIG = {
    "Home Loan": {
        "id": "home",
        "name": "Home Loan",
        "icon": "🏠",
        "badge_color": "blue",
        "default_term": 240,       # 20 years
        "min_term": 12,
        "max_term": 360,
        "default_amount": 3500000,
        "typical_amount": "₹15,00,000 – ₹1,50,00,000",
        "max_dti": 60.0,
        "secured": True,
        "interest_range": "8.4% – 9.5%",
        "assumed_annual_rate": 8.95,
        "collateral_note": "Mortgage of residential property",
    },
    "Personal Loan": {
        "id": "personal",
        "name": "Personal Loan",
        "icon": "👤",
        "badge_color": "purple",
        "default_term": 36,        # 3 years
        "min_term": 6,
        "max_term": 60,
        "default_amount": 300000,
        "typical_amount": "₹50,000 – ₹15,00,000",
        "max_dti": 45.0,           # Stricter DTI for unsecured
        "secured": False,
        "interest_range": "10.5% – 16.0%",
        "assumed_annual_rate": 13.25,
        "collateral_note": "Unsecured — high credit score required",
    },
    "Vehicle Loan": {
        "id": "vehicle",
        "name": "Vehicle Loan",
        "icon": "🚗",
        "badge_color": "teal",
        "default_term": 60,        # 5 years
        "min_term": 12,
        "max_term": 84,
        "default_amount": 800000,
        "typical_amount": "₹1,50,000 – ₹25,00,000",
        "max_dti": 50.0,
        "secured": True,
        "interest_range": "8.7% – 11.0%",
        "assumed_annual_rate": 9.85,
        "collateral_note": "Hypothecation of purchased vehicle",
    },
    "Education Loan": {
        "id": "education",
        "name": "Education Loan",
        "icon": "🎓",
        "badge_color": "amber",
        "default_term": 120,       # 10 years
        "min_term": 12,
        "max_term": 180,
        "default_amount": 1200000,
        "typical_amount": "₹2,00,000 – ₹40,00,000",
        "max_dti": 55.0,
        "secured": False,
        "interest_range": "8.5% – 11.5%",
        "assumed_annual_rate": 10.0,
        "collateral_note": "Parent/guardian co-borrower required",
    },
    "Agricultural Loan": {
        "id": "agricultural",
        "name": "Agricultural Loan",
        "icon": "🌾",
        "badge_color": "green",
        "default_term": 36,        # 3 years
        "min_term": 6,
        "max_term": 84,
        "default_amount": 400000,
        "typical_amount": "₹50,000 – ₹15,00,000",
        "max_dti": 65.0,           # Priority sector lending tolerance
        "secured": True,
        "interest_range": "7.0% – 9.0%",
        "assumed_annual_rate": 8.0,
        "collateral_note": "Kisan Credit / Agricultural land or crop backing",
    },
    "Business/MSME Loan": {
        "id": "business",
        "name": "Business/MSME Loan",
        "icon": "💼",
        "badge_color": "indigo",
        "default_term": 60,        # 5 years
        "min_term": 12,
        "max_term": 120,
        "default_amount": 1500000,
        "typical_amount": "₹5,00,000 – ₹75,00,000",
        "max_dti": 50.0,
        "secured": True,
        "interest_range": "9.5% – 14.0%",
        "assumed_annual_rate": 11.75,
        "collateral_note": "Commercial asset / Business cash-flow lien",
    },
}

# --------------------------------------------------------------------------
# Comprehensive Document Checklists for all 6 Loan Types
# --------------------------------------------------------------------------
LOAN_DOCUMENTS_CONFIG = {
    "Home Loan": {
        "id": "home",
        "name": "Home Loan",
        "tagline": "Financing for purchasing ready-built homes, under-construction apartments, or residential construction.",
        "icon": "🏠",
        "badge_color": "blue",
        "secured": True,
        "typical_amount": "₹15,00,000 – ₹1,50,00,000",
        "typical_term": "Up to 30 Years (360 Months)",
        "interest_range": "8.40% – 9.50% p.a.",
        "processing_time": "5 to 10 Banking Days",
        "min_cibil": 720,
        "max_dti": "60%",
        "categories": [
            {
                "category_name": "1. Identity & Residence Proofs (KYC)",
                "category_desc": "Mandatory for all primary applicants, co-borrowers, and guarantors.",
                "icon": "🪪",
                "docs": [
                    {
                        "name": "PAN Card (Permanent Account Number)",
                        "spec": "Mandatory government document for credit bureau verification and tax reporting.",
                        "status": "Mandatory",
                        "format": "Original for verification + self-attested copy",
                    },
                    {
                        "name": "Aadhaar Card / Passport / Voter ID",
                        "spec": "Government-issued identity proof with current residential address.",
                        "status": "Mandatory",
                        "format": "Self-attested copy or DigiLocker e-KYC",
                    },
                    {
                        "name": "Passport-Sized Photographs",
                        "spec": "Recent color photographs (3 copies each) of applicant and co-applicants.",
                        "status": "Mandatory",
                        "format": "High-resolution color prints",
                    },
                ],
            },
            {
                "category_name": "2. Income Proofs — Salaried Applicants",
                "category_desc": "Proves repayment capacity, employment tenure, and financial stability.",
                "icon": "💰",
                "docs": [
                    {
                        "name": "Latest 3 Months Salary Slips",
                        "spec": "Must detail gross salary, statutory deductions (PF, PT, TDS), and net take-home pay.",
                        "status": "Mandatory",
                        "format": "Company stamped or digital corporate HRMS slip",
                    },
                    {
                        "name": "Form 16 (Part A & B) / Last 2 Years ITR",
                        "spec": "Income Tax Return filings with computation of income certified by employer or IT Department.",
                        "status": "Mandatory",
                        "format": "Digitally signed Form 16 / ITR-V acknowledgement",
                    },
                    {
                        "name": "Last 6 Months Salary Bank Statements",
                        "spec": "Must show regular salary credits matching payslips; no consecutive cheque bounces.",
                        "status": "Mandatory",
                        "format": "Official bank-stamped PDF or NetBanking e-statement",
                    },
                    {
                        "name": "Employer ID Card & Official Corporate Email",
                        "spec": "Confirms employment vintage with current organization (minimum 1 year tenure required).",
                        "status": "Conditional",
                        "format": "Copy of corporate ID card + verification email",
                    },
                ],
            },
            {
                "category_name": "3. Income Proofs — Self-Employed & Professionals",
                "category_desc": "Required if applicant is a business proprietor, partner, doctor, CA, or freelancer.",
                "icon": "📈",
                "docs": [
                    {
                        "name": "Last 3 Years Audited Financial Statements",
                        "spec": "Balance sheet, Profit & Loss accounts, and audit schedules certified by a Chartered Accountant with UDIN.",
                        "status": "Mandatory",
                        "format": "CA certified copies with audit report",
                    },
                    {
                        "name": "Last 2 to 3 Years Income Tax Returns (ITR)",
                        "spec": "Full computation of income statement showing taxable business earnings and tax challans.",
                        "status": "Mandatory",
                        "format": "Official ITR-V filing acknowledgements",
                    },
                    {
                        "name": "Last 12 Months Operative Current Account Statement",
                        "spec": "Banking statement reflecting legitimate business turnovers, cashflows, and vendor payments.",
                        "status": "Mandatory",
                        "format": "Bank branch verified and stamped statement",
                    },
                    {
                        "name": "Business Registration Proof",
                        "spec": "GST Registration Certificate (GSTIN), Udyam MSME Certificate, Shop & Establishment Act license, or Partnership Deed.",
                        "status": "Mandatory",
                        "format": "Valid government certificate copy",
                    },
                ],
            },
            {
                "category_name": "4. Property & Legal Title Documents",
                "category_desc": "Evaluated by the lender's empanelled legal counsel and technical civil valuation engineers.",
                "icon": "🏛️",
                "docs": [
                    {
                        "name": "Registered Agreement for Sale / Sale Deed",
                        "spec": "Legally stamped agreement executed between buyer and seller/developer detailing total flat consideration and carpet area.",
                        "status": "Mandatory",
                        "format": "Registered legal stamp paper document",
                    },
                    {
                        "name": "30-Year Chain of Title Deeds & Allotment Letter",
                        "spec": "Historical title deeds establishing clear, undisputed ownership lineage of the land and building.",
                        "status": "Mandatory",
                        "format": "Certified true copies from Sub-Registrar Office",
                    },
                    {
                        "name": "Approved Building Plan & Commencement Certificate (CC)",
                        "spec": "Municipal authority approved layout plan & construction commencement permit (e.g. BDA, BMC, BBMP, GHMC, DTCP).",
                        "status": "Mandatory",
                        "format": "Sanctioned architectural blueprint",
                    },
                    {
                        "name": "Encumbrance Certificate (EC) for 13 to 30 Years",
                        "spec": "Government issued search report verifying that the property is completely free from prior legal charges, mortgages, or court attachments.",
                        "status": "Mandatory",
                        "format": "Form 15/16 from Sub-Registrar Office",
                    },
                    {
                        "name": "No Objection Certificate (NOC) from Society / Builder",
                        "spec": "Confirms the housing society / builder consents to mortgage lien creation in favor of the lending bank.",
                        "status": "Mandatory",
                        "format": "Original signed letter on official letterhead",
                    },
                    {
                        "name": "Latest Property Tax & Utility Receipts",
                        "spec": "Recent municipal tax assessment receipt and electricity/water connection bill in seller/owner name.",
                        "status": "Mandatory",
                        "format": "Latest paid receipt voucher",
                    },
                ],
            },
            {
                "category_name": "5. Down Payment & Obligation Records",
                "category_desc": "Proves borrower equity contribution and current existing debt obligations.",
                "icon": "🧾",
                "docs": [
                    {
                        "name": "Own Contribution (Margin Money) Receipts",
                        "spec": "Bank debits and builder money receipts proving payment of applicant's 10% to 20% down payment share.",
                        "status": "Mandatory",
                        "format": "Official builder receipts & bank debit statements",
                    },
                    {
                        "name": "Existing Active Loan Sanction Letters & Repayment Tracks",
                        "spec": "If paying active vehicle or personal loan EMIs, submit last 6 months repayment track to factor into DTI.",
                        "status": "Conditional",
                        "format": "Loan account statement or closure NOC",
                    },
                ],
            },
        ],
        "underwriting_tips": [
            "Maintain a CIBIL score of 720+ to qualify for lowest tier floating interest rates (8.40%).",
            "Keep total monthly debt obligations (FOIR/DTI) strictly under 60% of verified household net income.",
            "Verify that private developer projects are registered with state RERA (Real Estate Regulatory Authority).",
            "All co-owners of the property must compulsorily apply as co-borrowers in the loan application."
        ],
        "process_steps": [
            {"step": "1", "title": "Application & CIBIL Pull", "desc": "Submission of KYC & financial files; initial credit appraisal in 24 hours."},
            {"step": "2", "title": "Legal & Technical Audit", "desc": "Empanelled lawyers inspect property title; civil engineers estimate market valuation."},
            {"step": "3", "title": "Sanction Letter Issued", "desc": "Credit committee approves eligible loan amount, interest rate, and terms."},
            {"step": "4", "title": "Agreement & Disbursal", "desc": "Execution of loan agreement and direct fund transfer to builder/seller account."}
        ]
    },
    "Personal Loan": {
        "id": "personal",
        "name": "Personal Loan",
        "tagline": "Fast collateral-free unsecured financing for medical needs, travel, debt consolidation, or life milestones.",
        "icon": "👤",
        "badge_color": "purple",
        "secured": False,
        "typical_amount": "₹50,000 – ₹15,00,000",
        "typical_term": "Up to 5 Years (60 Months)",
        "interest_range": "10.50% – 16.00% p.a.",
        "processing_time": "24 to 48 Hours",
        "min_cibil": 730,
        "max_dti": "45%",
        "categories": [
            {
                "category_name": "1. KYC & Personal Identification",
                "category_desc": "Basic government credentials for instant digital underwriting.",
                "icon": "🪪",
                "docs": [
                    {
                        "name": "PAN Card",
                        "spec": "Primary document for credit bureau score check and regulatory AML/KYC guidelines.",
                        "status": "Mandatory",
                        "format": "Self-attested copy or DigiLocker e-PAN",
                    },
                    {
                        "name": "Aadhaar Card / Valid Passport / Voter ID",
                        "spec": "Must reflect applicant's current residential address and date of birth.",
                        "status": "Mandatory",
                        "format": "Aadhaar OTP-based paperless eKYC / self-attested copy",
                    },
                    {
                        "name": "Passport Sized Photograph",
                        "spec": "Recent color photograph of primary applicant.",
                        "status": "Mandatory",
                        "format": "Color photograph or digital selfie for video KYC",
                    },
                ],
            },
            {
                "category_name": "2. Income Proofs — Salaried Professionals",
                "category_desc": "Evaluates net monthly disposable cashflow for EMI serviceability.",
                "icon": "💼",
                "docs": [
                    {
                        "name": "Latest 3 Months Salary Slips",
                        "spec": "Must show basic pay, HRA, special allowances, PF deductions, and professional tax.",
                        "status": "Mandatory",
                        "format": "Company HR signed slip or password-protected PDF",
                    },
                    {
                        "name": "Last 3 to 6 Months Salary Account Bank Statement",
                        "spec": "Bank statement reflecting regular salary credits from employer. Minimum monthly net salary ₹25,000.",
                        "status": "Mandatory",
                        "format": "Bank e-statement directly fetched via Account Aggregator or NetBanking PDF",
                    },
                    {
                        "name": "Latest Form 16 / Income Tax Return",
                        "spec": "Annual earnings verification verifying stability of employment.",
                        "status": "Mandatory",
                        "format": "Form 16 Part A & B / ITR-V",
                    },
                    {
                        "name": "Official Corporate Employee ID Card",
                        "spec": "Confirms employment with category A/B/C corporate or government entity.",
                        "status": "Mandatory",
                        "format": "Company ID card copy + corporate email OTP confirmation",
                    },
                ],
            },
            {
                "category_name": "3. Income Proofs — Self-Employed Individuals",
                "category_desc": "For business proprietors, consultants, and independent practitioners.",
                "icon": "⚖️",
                "docs": [
                    {
                        "name": "Last 2 Years Income Tax Returns (ITR)",
                        "spec": "Income computation statement showing minimum annual business taxable income of ₹4,00,000.",
                        "status": "Mandatory",
                        "format": "ITR-V acknowledgement copies",
                    },
                    {
                        "name": "Last 6 Months Bank Statement of Main Account",
                        "spec": "Reflecting consistent transactional cashflow and healthy average quarterly balance (AQB).",
                        "status": "Mandatory",
                        "format": "Bank stamped PDF",
                    },
                    {
                        "name": "Proof of Business Vintage (>= 2 Years)",
                        "spec": "GST certificate, Udyam MSME certificate, or professional license showing at least 2 years continuous practice.",
                        "status": "Mandatory",
                        "format": "Government registration document",
                    },
                ],
            },
            {
                "category_name": "4. Banking & Repayment Setup",
                "category_desc": "Required for automated NACH/e-Mandate monthly EMI deduction.",
                "icon": "💳",
                "docs": [
                    {
                        "name": "Cancelled Cheque Leaf / Bank Passbook Copy",
                        "spec": "Must clearly show borrower name, bank account number, and IFSC code for disbursement and NACH setup.",
                        "status": "Mandatory",
                        "format": "Original personalized cancelled cheque",
                    },
                    {
                        "name": "Active Loan Track (if consolidating debt)",
                        "spec": "Foreclosure letter and last 3 months statement of credit card or existing loan being paid off.",
                        "status": "Conditional",
                        "format": "Lender issued loan statement",
                    },
                ],
            },
        ],
        "underwriting_tips": [
            "Unsecured personal loans require higher credit discipline: aim for a CIBIL score of 730+.",
            "Lenders apply strict Debt-to-Income (DTI) ceilings: total EMIs must not exceed 40% – 45% of net salary.",
            "Avoid multiple loan inquiries within a 30-day window to prevent hard-inquiry score drops.",
            "Borrowers employed with Tier-1 multinational corporations or central/state government qualify for discounted interest rates."
        ],
        "process_steps": [
            {"step": "1", "title": "Online Eligibility Check", "desc": "Instant automated pre-approval based on salary, age, and CIBIL score."},
            {"step": "2", "title": "Digital KYC & Bank Fetch", "desc": "Paperless Aadhaar OTP verification & Account Aggregator bank statement link."},
            {"step": "3", "title": "Automated Sanction", "desc": "Algorithmic underwriting generates digital loan agreement in minutes."},
            {"step": "4", "title": "Immediate Disbursal", "desc": "Electronic mandate setup and immediate NEFT/RTGS transfer to savings account."}
        ]
    },
    "Vehicle Loan": {
        "id": "vehicle",
        "name": "Vehicle Loan",
        "tagline": "Competitive secured financing for new or certified pre-owned four-wheelers and two-wheelers.",
        "icon": "🚗",
        "badge_color": "teal",
        "secured": True,
        "typical_amount": "₹1,50,000 – ₹25,00,000",
        "typical_term": "Up to 7 Years (84 Months)",
        "interest_range": "8.70% – 11.00% p.a.",
        "processing_time": "2 to 4 Banking Days",
        "min_cibil": 700,
        "max_dti": "50%",
        "categories": [
            {
                "category_name": "1. KYC & Personal Documents",
                "category_desc": "Identity verification and driving credentials.",
                "icon": "🪪",
                "docs": [
                    {
                        "name": "PAN Card & Aadhaar Card",
                        "spec": "Mandatory identity and current residential address proof.",
                        "status": "Mandatory",
                        "format": "Self-attested photocopies or DigiLocker verification",
                    },
                    {
                        "name": "Valid Driving License",
                        "spec": "Government driving license proving authorization to operate four-wheeler/two-wheeler.",
                        "status": "Mandatory",
                        "format": "Copy of smart card driving license",
                    },
                    {
                        "name": "Passport-Sized Photographs",
                        "spec": "2 recent color photographs of applicant and guarantor (if applicable).",
                        "status": "Mandatory",
                        "format": "Color physical prints",
                    },
                ],
            },
            {
                "category_name": "2. Income Documents",
                "category_desc": "Proves monthly debt servicing capacity for the requested vehicle loan EMI.",
                "icon": "💰",
                "docs": [
                    {
                        "name": "Latest 3 Months Salary Slips (Salaried)",
                        "spec": "Details regular gross and net earnings; minimum monthly income ₹20,000.",
                        "status": "Mandatory (Salaried)",
                        "format": "Employer certified salary slips",
                    },
                    {
                        "name": "Last 6 Months Bank Statement",
                        "spec": "Showing consistent income credits and healthy balance to service auto loan EMI.",
                        "status": "Mandatory",
                        "format": "Bank verified PDF or stamped passbook",
                    },
                    {
                        "name": "Last 2 Years ITR with Computation (Self-Employed)",
                        "spec": "Demonstrates stable business revenue and net annual earnings above ₹3,00,000.",
                        "status": "Mandatory (Self-Employed)",
                        "format": "ITR-V acknowledgement copies",
                    },
                    {
                        "name": "Form 16 / Appointment Letter",
                        "spec": "Shows proof of employment stability (minimum 1 continuous year of work experience).",
                        "status": "Conditional",
                        "format": "Copy signed by applicant",
                    },
                ],
            },
            {
                "category_name": "3. Vehicle-Specific Documents",
                "category_desc": "Required from the authorized vehicle dealership or pre-owned seller.",
                "icon": "🚗",
                "docs": [
                    {
                        "name": "Official Proforma Invoice / Quotation",
                        "spec": "Itemized cost breakdown from authorized showroom detailing ex-showroom price, road tax, and insurance.",
                        "status": "Mandatory",
                        "format": "Dealer issued stamped proforma invoice",
                    },
                    {
                        "name": "Down Payment (Margin Money) Receipt",
                        "spec": "Receipt showing advance token payment (usually 10% – 20% on-road price) paid directly to dealership.",
                        "status": "Mandatory",
                        "format": "Official showroom receipt voucher",
                    },
                    {
                        "name": "Used Vehicle Documents (If Pre-Owned Car)",
                        "spec": "Original Registration Certificate (RC Book), valid Comprehensive Insurance, Pollution (PUC) certificate, and RTO Form 29 & 30.",
                        "status": "Conditional (Used cars only)",
                        "format": "RC book copy + RTO transfer papers",
                    },
                ],
            },
            {
                "category_name": "4. Post-Disbursal Collateral Hypothecation",
                "category_desc": "Required to protect lender's legal charge on the vehicle asset.",
                "icon": "🛡️",
                "docs": [
                    {
                        "name": "RTO Form 34 (Hypothecation Endorsement)",
                        "spec": "Mandatory RTO form endorsing bank's hypothecation lien on the permanent vehicle Registration Certificate (RC).",
                        "status": "Mandatory",
                        "format": "Signed RTO Form 34",
                    },
                    {
                        "name": "Comprehensive Vehicle Insurance Policy",
                        "spec": "Must list lending bank as 'Hypothecated to [Bank Name]' in the insurance schedule.",
                        "status": "Mandatory",
                        "format": "First year comprehensive policy copy",
                    },
                ],
            },
        ],
        "underwriting_tips": [
            "Most lenders finance 85% to 100% of the ex-showroom price depending on applicant credit score.",
            "A minimum CIBIL score of 700 is recommended for attractive interest rates on 4-wheeler loans.",
            "Opting for a 5-year tenure instead of 7 years significantly reduces total interest outgo.",
            "Lender lien on the RC book is removed via Form 35 (NOC) once the loan is fully repaid."
        ],
        "process_steps": [
            {"step": "1", "title": "Showroom Quotation", "desc": "Select vehicle and obtain official proforma quotation from authorized dealer."},
            {"step": "2", "title": "Credit Appraisal", "desc": "Submission of KYC & salary proofs; bank sanctions auto loan within 48 hours."},
            {"step": "3", "title": "Delivery Order (DO)", "desc": "Bank issues Delivery Order to dealership after margin money confirmation."},
            {"step": "4", "title": "Vehicle Delivery & RC", "desc": "Drive home vehicle; dealership registers vehicle with bank hypothecation."}
        ]
    },
    "Education Loan": {
        "id": "education",
        "name": "Education Loan",
        "tagline": "Empowering higher education for undergraduate, postgraduate, and professional degrees in premier Indian and foreign universities.",
        "icon": "🎓",
        "badge_color": "amber",
        "secured": False,
        "typical_amount": "₹2,00,000 – ₹40,00,000",
        "typical_term": "Up to 15 Years (180 Months)",
        "interest_range": "8.50% – 11.50% p.a.",
        "processing_time": "7 to 14 Banking Days",
        "min_cibil": 680,
        "max_dti": "55%",
        "categories": [
            {
                "category_name": "1. Student Credentials & Academic Records",
                "category_desc": "Academic excellence and standardized entrance test records.",
                "icon": "🎓",
                "docs": [
                    {
                        "name": "Student KYC (PAN & Aadhaar)",
                        "spec": "Government identity and address proof of the student applicant.",
                        "status": "Mandatory",
                        "format": "Self-attested copies",
                    },
                    {
                        "name": "Valid Passport (Mandatory for Overseas Studies)",
                        "spec": "Passport valid for at least 6 months beyond the duration of the international course.",
                        "status": "Mandatory (Overseas)",
                        "format": "Photocopy of first and last pages",
                    },
                    {
                        "name": "Academic Marksheets & Passing Certificates",
                        "spec": "Class 10th marksheet, Class 12th marksheet, and Bachelor degree semester transcripts / convocation degree.",
                        "status": "Mandatory",
                        "format": "Attested marksheet copies",
                    },
                    {
                        "name": "Entrance Exam Scorecards",
                        "spec": "Standardized scores (GRE, GMAT, IELTS, TOEFL, SAT, CAT, NEET, JEE, GATE, CLAT).",
                        "status": "Mandatory",
                        "format": "Official scorecard printout",
                    },
                ],
            },
            {
                "category_name": "2. Admission & University Cost Breakdown",
                "category_desc": "Authenticates legitimate institutional admission and total program financing needs.",
                "icon": "🏫",
                "docs": [
                    {
                        "name": "Unconditional Admission / Offer Letter",
                        "spec": "Official offer letter from university confirming admission, course start date, and program duration.",
                        "status": "Mandatory",
                        "format": "Official university letterhead / portal PDF",
                    },
                    {
                        "name": "Detailed Fee Structure Breakdown",
                        "spec": "Itemized schedule from university detailing tuition fees, hostel/dormitory costs, library, lab, travel, and books.",
                        "status": "Mandatory",
                        "format": "University fee schedule document",
                    },
                    {
                        "name": "I-20 Form (for USA) / CAS Statement (for UK)",
                        "spec": "Official government immigration certificate verifying approved international student status and cost of attendance.",
                        "status": "Mandatory (Overseas)",
                        "format": "Signed I-20 / CAS letter",
                    },
                ],
            },
            {
                "category_name": "3. Co-Borrower (Parent / Guardian) Financials",
                "category_desc": "Parents or legal guardians act as primary co-borrowers responsible for debt servicing.",
                "icon": "👨‍👩‍👧‍👦",
                "docs": [
                    {
                        "name": "Co-Borrower KYC (PAN & Aadhaar)",
                        "spec": "Identity and address proof of parent, spouse, or guardian acting as co-borrower.",
                        "status": "Mandatory",
                        "format": "Self-attested copies",
                    },
                    {
                        "name": "Co-Borrower 3 Months Salary Slips & Form 16",
                        "spec": "If salaried, provides regular proof of monthly income to service simple interest during moratorium.",
                        "status": "Mandatory (Salaried)",
                        "format": "Company issued salary slips + Form 16",
                    },
                    {
                        "name": "Co-Borrower Last 2 Years ITR (Self-Employed)",
                        "spec": "If running business or profession, provides audited tax returns with computation of income.",
                        "status": "Mandatory (Self-Employed)",
                        "format": "ITR-V acknowledgement copies",
                    },
                    {
                        "name": "Last 6 Months Bank Account Statement",
                        "spec": "Operative bank account statement of co-borrower verifying regular cashflows and AQB balance.",
                        "status": "Mandatory",
                        "format": "Bank stamped statement",
                    },
                ],
            },
            {
                "category_name": "4. Collateral Security (For Loans Exceeding ₹7.5 Lakhs)",
                "category_desc": "RBI regulations require tangible collateral security for major domestic or international loan sanctions.",
                "icon": "🔐",
                "docs": [
                    {
                        "name": "Property Title Deed / Fixed Deposit Receipt",
                        "spec": "Registered title deed of residential/commercial property or Bank Fixed Deposit (FD) / NSC certificate for lien marking.",
                        "status": "Conditional (> ₹7.5 Lakhs)",
                        "format": "Original title documents or FD receipt",
                    },
                    {
                        "name": "30-Year Encumbrance Certificate & Valuation",
                        "spec": "Clear legal search report from empanelled advocate and fair market valuation report from approved valuer.",
                        "status": "Conditional (Property collateral)",
                        "format": "Legal & valuation reports",
                    },
                ],
            },
        ],
        "underwriting_tips": [
            "Education loans offer a Moratorium Period: Course duration + 6 to 12 months grace period before EMI repayment begins.",
            "Borrowers can claim 100% tax deduction on interest paid under Section 80E of Income Tax Act for up to 8 years.",
            "Loans up to ₹7.5 Lakhs are eligible for Credit Guarantee Fund Scheme for Education Loans (CGFSEL) with zero collateral.",
            "Premier institutions (IITs, IIMs, Ivy League) qualify for premier scholar schemes with waived margin money and lower interest rates."
        ],
        "process_steps": [
            {"step": "1", "title": "Offer Letter Received", "desc": "Secure admission offer from recognized domestic or international university."},
            {"step": "2", "title": "Vidya Lakshmi / Bank Portal", "desc": "Submit academic transcripts, fee schedule, and co-borrower income documents."},
            {"step": "3", "title": "Sanction & Solvency Letter", "desc": "Bank sanctions loan and provides financial solvency certificate for student visa."},
            {"step": "4", "title": "Semester-Wise Disbursal", "desc": "Direct institutional wire transfer to foreign university for tuition & living forex card."}
        ]
    },
    "Agricultural Loan": {
        "id": "agricultural",
        "name": "Agricultural Loan",
        "tagline": "Subsidized priority sector credit for farmers, crop cultivation, dairy farming, farm equipment, and irrigation systems.",
        "icon": "🌾",
        "badge_color": "green",
        "secured": True,
        "typical_amount": "₹50,000 – ₹15,00,000",
        "typical_term": "Up to 7 Years (84 Months)",
        "interest_range": "7.00% – 9.00% p.a.",
        "processing_time": "3 to 7 Banking Days",
        "min_cibil": 650,
        "max_dti": "65%",
        "categories": [
            {
                "category_name": "1. Farmer KYC & Demographic Credentials",
                "category_desc": "Government identification for agricultural subsidy and interest subvention eligibility.",
                "icon": "🪪",
                "docs": [
                    {
                        "name": "Aadhaar Card & Voter ID Card",
                        "spec": "Mandatory government identity proofs matching village land revenue records.",
                        "status": "Mandatory",
                        "format": "Self-attested copy with village address",
                    },
                    {
                        "name": "PAN Card or Form 60",
                        "spec": "PAN card or Form 60 declaration for agricultural income exemption.",
                        "status": "Mandatory",
                        "format": "Original copy or Form 60 declaration",
                    },
                    {
                        "name": "Passport-Sized Photographs",
                        "spec": "3 recent color photographs of farmer applicant and joint-owners.",
                        "status": "Mandatory",
                        "format": "Physical color prints",
                    },
                ],
            },
            {
                "category_name": "2. Agricultural Land Records & Ownership",
                "category_desc": "Validates cultivable landholding acreage and ownership title.",
                "icon": "🌱",
                "docs": [
                    {
                        "name": "Land Record Extract (7/12 & 8A / Patta / Chitta / Khasra-Khatauni)",
                        "spec": "Latest certified revenue extract detailing survey numbers, land area, owner names, and crop patterns.",
                        "status": "Mandatory",
                        "format": "Certified extract issued by Talathi / Tehsildar / VRO",
                    },
                    {
                        "name": "Land Revenue Tax (Lagaan) Paid Receipt",
                        "spec": "Recent municipal or gram panchayat land revenue receipt confirming up-to-date tax payments.",
                        "status": "Mandatory",
                        "format": "Current financial year tax receipt",
                    },
                    {
                        "name": "Crop Cultivation Certificate (Girdawari)",
                        "spec": "Official revenue department record verifying seasonal crops cultivated (Kharif, Rabi, or Cash crops).",
                        "status": "Mandatory",
                        "format": "Patwari / Revenue inspector inspection report",
                    },
                    {
                        "name": "Tenancy Agreement (For Tenant Farmers / Oral Lessees)",
                        "spec": "Registered or certified land lease agreement if farming leased cultivable land.",
                        "status": "Conditional",
                        "format": "Lease deed / Joint Liability Group (JLG) declaration",
                    },
                ],
            },
            {
                "category_name": "3. Banking & Credit History Records",
                "category_desc": "Ensures no duplicate loans or default liabilities on same land parcel.",
                "icon": "🏦",
                "docs": [
                    {
                        "name": "Kisan Credit Card (KCC) Passbook / Account Statement",
                        "spec": "Existing KCC account statement or operative savings bank passbook for past 12 months.",
                        "status": "Mandatory",
                        "format": "Bank passbook copy with entry updates",
                    },
                    {
                        "name": "No Dues Certificate (NDC)",
                        "spec": "Certificate from local Primary Agricultural Credit Society (PACS) and regional rural banks confirming zero overdue defaults.",
                        "status": "Mandatory",
                        "format": "Original NDC letter from credit societies",
                    },
                ],
            },
            {
                "category_name": "4. Purpose & Machinery Quotations (For Agri-Term Loans)",
                "category_desc": "Required if applying for tractor purchase, solar pump, drip irrigation, or cold storage construction.",
                "icon": "🚜",
                "docs": [
                    {
                        "name": "Authorized Dealer Quotation",
                        "spec": "Itemized quotation from certified farm machinery / tractor showroom outlining model, subsidy, and net price.",
                        "status": "Conditional (Term loan)",
                        "format": "Dealer issued stamped proforma quotation",
                    },
                    {
                        "name": "Detailed Project Report (DPR) for Allied Activities",
                        "spec": "Feasibility report for dairy farming, poultry setup, horticulture, polyhouse, or food processing unit.",
                        "status": "Conditional (Agri-business)",
                        "format": "NABARD approved format project report",
                    },
                ],
            },
        ],
        "underwriting_tips": [
            "Interest Subvention Scheme: 3% additional interest incentive for prompt repayment, bringing net effective interest down to 4% p.a.",
            "Crop insurance coverage under Pradhan Mantri Fasal Bima Yojana (PMFBY) is integrated with KCC crop loan disbursals.",
            "Agricultural loans up to ₹1.60 Lakhs are completely collateral-free with no mortgage charge on farmland.",
            "Repayment cycles are flexible and synchronized with harvest and crop marketing seasons."
        ],
        "process_steps": [
            {"step": "1", "title": "Application & Land Survey", "desc": "Submission of 7/12 or Patta land records at rural branch or NABARD kiosk."},
            {"step": "2", "title": "Field Officer Verification", "desc": "Bank field officer visits farmland to inspect crop standing and soil productivity."},
            {"step": "3", "title": "Scale of Finance Fixation", "desc": "District Level Technical Committee (DLTC) determines credit limit per acre."},
            {"step": "4", "title": "KCC Card / Direct Disbursal", "desc": "Kisan Credit Card issued for ATM withdrawals & purchase of seeds/fertilizers."}
        ]
    },
    "Business/MSME Loan": {
        "id": "business",
        "name": "Business/MSME Loan",
        "tagline": "Working capital facilities, machinery term loans, and credit lines for Micro, Small, and Medium Enterprises.",
        "icon": "💼",
        "badge_color": "indigo",
        "secured": True,
        "typical_amount": "₹5,00,000 – ₹75,00,000",
        "typical_term": "Up to 10 Years (120 Months)",
        "interest_range": "9.50% – 14.00% p.a.",
        "processing_time": "7 to 14 Banking Days",
        "min_cibil": 700,
        "max_dti": "50%",
        "categories": [
            {
                "category_name": "1. Entity & Promoter KYC Documentation",
                "category_desc": "Legal constitution documents for Proprietorships, Partnerships, LLPs, and Private Limited Companies.",
                "icon": "📜",
                "docs": [
                    {
                        "name": "Entity PAN Card",
                        "spec": "Company / Firm PAN card along with personal PAN & Aadhaar of all Directors, Partners, or Proprietor.",
                        "status": "Mandatory",
                        "format": "Self-attested photocopies",
                    },
                    {
                        "name": "Certificate of Incorporation & Memorandum of Association (MOA/AOA)",
                        "spec": "Mandatory for Companies; Partnership Deed for Partnership firms; LLP Agreement for LLPs.",
                        "status": "Mandatory",
                        "format": "Certified true copy of statutory charter",
                    },
                    {
                        "name": "Udyam / MSME Registration Certificate",
                        "spec": "Official Ministry of MSME registration certificate enabling priority lending and interest subsidies.",
                        "status": "Mandatory",
                        "format": "Official Udyam portal digital certificate",
                    },
                    {
                        "name": "GST Registration Certificate (GSTIN)",
                        "spec": "Valid GST registration certificate for all operating business locations and warehouses.",
                        "status": "Mandatory",
                        "format": "Form GST REG-06 download",
                    },
                ],
            },
            {
                "category_name": "2. Financial Statements & Statutory Audits",
                "category_desc": "Evaluated by credit committee to assess Debt Service Coverage Ratio (DSCR) and operating margins.",
                "icon": "📊",
                "docs": [
                    {
                        "name": "Last 3 Years Audited Balance Sheet & P&L Statements",
                        "spec": "Complete audit reports with schedules, notes to accounts, depreciation schedule, and CA membership UDIN.",
                        "status": "Mandatory",
                        "format": "Chartered Accountant signed and sealed financial sets",
                    },
                    {
                        "name": "Tax Audit Report (Form 3CA/3CB & Form 3CD)",
                        "spec": "Mandatory if annual business turnover exceeds statutory income tax audit thresholds.",
                        "status": "Mandatory",
                        "format": "Official e-filing tax audit report",
                    },
                    {
                        "name": "Last 3 Years Income Tax Returns (ITR)",
                        "spec": "Company and promoter ITR acknowledgements along with complete computation of income.",
                        "status": "Mandatory",
                        "format": "ITR-V acknowledgement copies",
                    },
                    {
                        "name": "Provisional Financials & Projected CMA Data",
                        "spec": "Current financial year provisional balance sheet and Credit Monitoring Arrangement (CMA) projections for next 2 years.",
                        "status": "Mandatory",
                        "format": "CA certified CMA report",
                    },
                ],
            },
            {
                "category_name": "3. Banking & GST Revenue Validation",
                "category_desc": "Verifies true business sales volume, customer collections, and operational cashflow health.",
                "icon": "🏦",
                "docs": [
                    {
                        "name": "Last 12 Months Current Account Bank Statements",
                        "spec": "Bank statements of all primary business operative accounts, cash credit (CC), or overdraft (OD) accounts.",
                        "status": "Mandatory",
                        "format": "Bank branch stamped statements or e-statements",
                    },
                    {
                        "name": "Last 12 Months GSTR-3B & GSTR-1 Filings",
                        "spec": "Monthly GST sales returns verifying actual gross business turnover matching bank credits.",
                        "status": "Mandatory",
                        "format": "GST portal filing acknowledgements",
                    },
                    {
                        "name": "Existing Borrowing Sanction Letters & Repayment Track",
                        "spec": "Details of existing working capital limits, term loans, and letter of credit facilities with any bank/NBFC.",
                        "status": "Conditional",
                        "format": "Sanction letters + last 6 months loan statements",
                    },
                ],
            },
            {
                "category_name": "4. Collateral & Machinery Documents (For Secured Term Loans)",
                "category_desc": "Asset backing required for loans not covered under CGTMSE credit guarantee.",
                "icon": "🏭",
                "docs": [
                    {
                        "name": "Commercial / Industrial Property Title Deeds",
                        "spec": "Original title deeds of factory land, commercial office, or residential collateral offered as primary/collateral security.",
                        "status": "Conditional (Secured loans)",
                        "format": "Original registered deed sets",
                    },
                    {
                        "name": "Machinery Proforma Invoices & Quotations",
                        "spec": "Detailed manufacturer quotation for plant, machinery, or industrial equipment being purchased with term loan.",
                        "status": "Conditional (Machinery loan)",
                        "format": "Manufacturer quotation with technical specs",
                    },
                ],
            },
        ],
        "underwriting_tips": [
            "CGTMSE Scheme: Collateral-free loans up to ₹5.00 Crores available for eligible manufacturing and services MSMEs under government guarantee.",
            "Maintain a healthy Debt Service Coverage Ratio (DSCR > 1.5) to ensure comfortable operating cashflows for EMI repayments.",
            "Ensure GST turnover closely correlates with bank account deposits; wide variances trigger credit queries.",
            "Both Company and Directors/Promoters commercial credit bureau scores (CIBIL CMR Rank 1–3) are evaluated."
        ],
        "process_steps": [
            {"step": "1", "title": "CMA Data & File Intake", "desc": "Submission of audited financials, 12-month bank statements, and CMA data."},
            {"step": "2", "title": "Factory / Office Unit Visit", "desc": "Bank credit manager visits operational premises to assess inventory and production."},
            {"step": "3", "title": "Credit Committee Sanction", "desc": "Underwriting team calculates working capital gap and issues formal sanction letter."},
            {"step": "4", "title": "Charge Creation & Disbursal", "desc": "ROC charge filing (CHG-1) on MCA portal and working capital / term loan activation."}
        ]
    }
}

# --------------------------------------------------------------------------
# Dataset schema
# --------------------------------------------------------------------------
# The unique record identifier. Dropped during preprocessing.
ID_COLUMN: str = "Loan_ID"

TARGET_COLUMN: str = "Loan_Status"
TARGET_POSITIVE_LABEL: str = "Y"
TARGET_NEGATIVE_LABEL: str = "N"
TARGET_LABEL_MAP = {"Eligible": 1, "Not Eligible": 0}
TARGET_DISPLAY_NAMES = {1: "Eligible", 0: "Not Eligible"}

# Authentic Kaggle / Analytics Vidhya dataset features (11 features total).
# The original dataset specifically reflects Home/Housing loan applications.
# Loan_Type is retained in the web interface and underwriting rule engine for
# multi-product education and document guidance, but the ML estimator itself
# is strictly trained on the authentic 11-feature schema.
NUMERIC_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Human-friendly labels + dropdown choices for the Flask form.
CATEGORICAL_CHOICES = {
    "Loan_Type": LOAN_TYPES,
    "Gender": ["Male", "Female"],
    "Married": ["Yes", "No"],
    "Dependents": ["0", "1", "2", "3", "3+"],
    "Education": ["Graduate", "Not Graduate"],
    "Self_Employed": ["Yes", "No"],
    "Property_Area": ["Urban", "Semiurban", "Rural"],
    "Has_Existing_Loans": ["Yes", "No"],
}

FIELD_LABELS = {
    "Loan_Type": "Type of Loan",
    "Gender": "Gender",
    "Married": "Marital Status",
    "Dependents": "Number of Dependents",
    "Education": "Education Level",
    "Self_Employed": "Self-Employed",
    "Property_Area": "Property Area",
    "ApplicantIncome": "Applicant Monthly Income (₹)",
    "CoapplicantIncome": "Co-Applicant Monthly Income (₹)",
    "LoanAmount": "Loan Amount Requested (₹)",
    "Loan_Amount_Term": "Loan Term (months)",
    "Credit_History": "Credit History Meets Guidelines",
    # --- Existing-loan fields ---
    "Has_Existing_Loans": "Do you have any existing active loans?",
    "Num_Existing_Loans": "Number of Existing Active Loans",
    "Existing_Monthly_EMI": "Total Monthly EMI on Existing Loans (₹)",
}

# Fields related to existing debt obligations
EXISTING_LOAN_FIELDS = [
    "Has_Existing_Loans",
    "Num_Existing_Loans",
    "Existing_Monthly_EMI",
]

# Numeric validation upper bounds (prevent extreme/overflow inputs)
MAX_APPLICANT_INCOME: float = 100_000_000.0
MAX_COAPPLICANT_INCOME: float = 100_000_000.0
MAX_LOAN_AMOUNT: float = 1_000_000_000.0
MAX_LOAN_TERM_MONTHS: float = 600.0
MAX_EXISTING_LOANS: int = 20
MAX_EXISTING_MONTHLY_EMI: float = 100_000_000.0

# Affordability thresholds used in the post-model gate (predict.py)
DEFAULT_ASSUMED_ANNUAL_RATE: float = 8.95
MAX_TOTAL_DTI: float = 60.0   # Default baseline DTI limit (varies by Loan_Type in predict.py)
MIN_NET_DISPOSABLE: float = 0.0  # ₹ — reject if net income after all EMIs is negative

# --------------------------------------------------------------------------
# Candidate models (name -> whether predict_proba is available is discovered
# at runtime; every one of these five is REQUIRED by the assignment brief)
# --------------------------------------------------------------------------
CANDIDATE_MODEL_NAMES = [
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "KNN",
    "GradientBoosting",
    "HistGradientBoosting",
    "LightGBM",
]

# Optional neural-network comparison. Left False by default: with ~614 rows
# and 12 input features, a Keras MLP has nothing meaningful to learn beyond
# what a Gradient Boosting / Logistic Regression model already captures, and
# it would almost certainly overfit or add noise to the comparison. See the
# README "Why no TensorFlow model" section for the full justification.
INCLUDE_NEURAL_NETWORK: bool = False

# --------------------------------------------------------------------------
# Flask & Production Security Configuration
# --------------------------------------------------------------------------
def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


APP_ENV: str = (
    os.environ.get("APP_ENV") or os.environ.get("FLASK_ENV") or "development"
).strip().lower()
IS_PRODUCTION: bool = APP_ENV in {"prod", "production"}

_ENV_SECRET_KEY: str | None = os.environ.get("SECRET_KEY")
_INSECURE_DEFAULTS = {"dev-only-insecure-key-change-me", "replace-with-a-64-char-random-hex-secret", "changeme"}
SECRET_KEY_CONFIGURED: bool = bool(
    _ENV_SECRET_KEY
    and len(_ENV_SECRET_KEY.strip()) >= 16
    and _ENV_SECRET_KEY.strip() not in _INSECURE_DEFAULTS
)


def resolve_secret_key() -> str:
    """Return SECRET_KEY from environment; raise in production if missing/weak."""
    env_val = os.environ.get("SECRET_KEY")
    valid = bool(
        env_val
        and len(env_val.strip()) >= 16
        and env_val.strip() not in _INSECURE_DEFAULTS
    )
    if IS_PRODUCTION and not valid:
        raise RuntimeError(
            "SECRET_KEY environment variable (>= 16 non-default chars) is required in production."
        )
    if valid and env_val is not None:
        return env_val.strip()
    return secrets.token_hex(32)


SECRET_KEY: str = resolve_secret_key()

# Debug mode is OFF by default. Never enable in production.
FLASK_DEBUG: bool = False if IS_PRODUCTION else _env_bool("FLASK_DEBUG", default=False)

# Cookie & Transport Security (Flask-Talisman + Flask session cookies)
FORCE_HTTPS: bool = _env_bool("FORCE_HTTPS", default=IS_PRODUCTION)
SESSION_COOKIE_SECURE: bool = _env_bool("SESSION_COOKIE_SECURE", default=True)
SESSION_COOKIE_HTTPONLY: bool = True
SESSION_COOKIE_SAMESITE: str = "Lax"

# Request Limits & CORS
MAX_CONTENT_LENGTH: int = _env_int("MAX_CONTENT_LENGTH", default=64 * 1024, minimum=1024)
CORS_ALLOWED_ORIGINS: list[str] = [
    origin.strip().rstrip("/")
    for origin in os.environ.get("CORS_ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]

# Flask-Limiter (Redis-backed via REDIS_URL, with in-memory fallback in dev)
REDIS_URL: str = os.environ.get("REDIS_URL", "").strip()
RATELIMIT_STORAGE_URI: str = REDIS_URL if REDIS_URL else "memory://"
RATE_LIMIT_ENABLED: bool = _env_bool("RATE_LIMIT_ENABLED", default=True)
RATE_LIMIT_PREDICT: str = os.environ.get("RATE_LIMIT_PREDICT", "20 per minute").strip()
RATE_LIMIT_API: str = os.environ.get("RATE_LIMIT_API", "60 per minute").strip()
RATE_LIMIT_GLOBAL: str = os.environ.get("RATE_LIMIT_GLOBAL", "120 per minute").strip()
TRUST_PROXY_COUNT: int = _env_int("TRUST_PROXY_COUNT", default=1 if IS_PRODUCTION else 0, minimum=0)

# Strict CSP allowing only self assets and Bootstrap CDN
BOOTSTRAP_CDN_ORIGINS: list[str] = [
    "https://cdn.jsdelivr.net",
    "https://stackpath.bootstrapcdn.com",
]
