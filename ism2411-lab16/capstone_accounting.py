"""
ISM2411 Capstone - Accounts Payable Ledger Analysis
Author: Sophia Nofsinger
Date: December 6, 2026

Business Questions:
    1. Which vendors and payment terms have the highest rate of late payments?
    2. Which departments spend the most money, and which expense categories contribute the most?
    3. How does company spending change throughout the year?

AI Disclosure: ChatGPT was used to help understand Python concepts, troubleshoot errors, and review my code.
"""

import pandas as pd
import matplotlib.pyplot as plt
import calendar
from pathlib import Path

# ==========================================
# ── 1. LOAD ──
# ==========================================

DATA_FILE = Path(__file__).parent / "data" / "capstone_accounting.csv"
CHARTS_DIR = Path(__file__).parent / "charts"
CHARTS_DIR.mkdir(exist_ok=True)
df = pd.read_csv(DATA_FILE)
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Pre-Cleaning Observations:
# 1. 5000 rows(invoices), and 8 columns.
# 2. Invoice Date has 29 missing values.
# 3. Department has 103 missing values.
# 4. Days To Pay has 96 missing values.
# 5. Amount stored as text instead of numeric.
# 6. Invoice Date is stored as text(str) instead of datetime.
# 7. There are 40 exact duplicate rows.
# 8. Expense category has inconsistent capitalization, spelling, and spacing.
# 9. Days to Pay contains value of 9,999.

# ==========================================
# ── 2. CLEAN ──
# ==========================================

# Reason: Standardizing columns makes it easier to read and reference later.
df.columns = df.columns.str.lower().str.replace(" ", "_") # Makes column names easier to read.
# Investigate Categories and Data Issues
print("\nExpense Categories:")
print(df["expense_category"].value_counts())
print("\nDepartments:")
print(df["department"].value_counts())
print("\nPayment Terms:")
print(df["payment_terms"].value_counts())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nAmount Examples:", df["amount"].head(15).to_list())
# Remove Exact Duplicates
# Reason: Duplicate records would cause invoices and spending to be counted more than once.
df = df.drop_duplicates()
print(df[df["days_to_pay"] == 9999]) # Find which invoice has a 9999 payment time
print("Duplicate invoice numbers:", df["invoice_number"].duplicated().sum())
# Fix Category Typos
# Reason: Standardizing capitalization and spacing prevents the same category from being counted separately.
df["expense_category"] = df["expense_category"].str.strip().str.title()
# Reason: Correcting misspelled categories so expenses are grouped under the correct category. 
df["expense_category"] = df["expense_category"].replace(
    {"Office Suplies": "Office Supplies", "Sofware": "Software"})
# Replace 9999 with NaN (Since it's a placeholder, it might ruin averages)
print("\nPayment duration investigation:")
print(df["days_to_pay"].describe())
print("\nNegative payment duration:")
print(df[df["days_to_pay"] < 0])
# Reason: The value is an invalid placeholder, so it should be treated as missing.
df["days_to_pay"] = df["days_to_pay"].replace(9999, float("nan"))
# Reason: Converting dates to datetime allows invoices to be grouped and compared by month.
df["invoice_date"] = pd.to_datetime(df["invoice_date"], format="mixed", errors="coerce")
print("Missing dates after parsing:", df["invoice_date"].isnull().sum())
# Convert amount from text to float
# Reason: Converting to numeric lets spending calculations work
df["amount"] = pd.to_numeric(
    df["amount"]
    .astype("string")
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False),
    errors="coerce"
)
# Identify Credit Memos
credit_memos = df[df["amount"] < 0]
print("\nCREDIT MEMO ANALYSIS:")
print("Number of credit memos:", len(credit_memos))
print("Total credit amount: $", credit_memos["amount"].sum())
# Calculate Gross Spending, Credits, and Net Spending
# Reason: Separating positive spending from negative credit memos allows gross spending, credits,
# and net spending to be calculated accurately.
gross_spending = df.loc[df["amount"] > 0, "amount"].sum()
total_credits = df.loc[df["amount"] < 0, "amount"].sum()
net_spending = df["amount"].sum()
print("\nSPENDING SUMMARY:")
print(f"Gross Spending: ${gross_spending:,.2f}")
print(f"Total Credits: ${total_credits:,.2f}")
print(f"Net Spending: ${net_spending:,.2f}")
# Handle missing values
# Reason: Keeping invoices with missing departments prevents spending data from being discarded.
df["department"] = df["department"].fillna("Unknown")
print("\nMissing expense categories:", df["expense_category"].isna().sum())
# Keep missing categories under unknown
# Reason: spending is included in analysis
df["expense_category"] = df["expense_category"].fillna("Unknown")
print("\nFINAL DATA CHECK:")
df.info()
print(df.isnull().sum())
print(df["expense_category"].value_counts())
print(df.describe())

# ==========================================
# ── 3. DERIVED COLUMNS ──
# ==========================================

# Extract month and month name from invoice date.
# Reason: Lets spending be grouped and compared throughout the year.
df["month"] = df["invoice_date"].dt.month
df["month_name"] = df["invoice_date"].dt.month_name()
# Extract the number of days allowed by each payment term.
df["allowed_days"] = (
    df["payment_terms"]
    .str.extract(r"(\d+)", expand=False)
    .astype(float)
)
# Identify invoices paid after their payment deadline.
# Reason: An invoice can't be classified as late if either its actual payment time or its allowed payment time is unknown.
df["paid_late"] = (
    df["days_to_pay"] > df["allowed_days"]
).astype("boolean")
df.loc[
    df["days_to_pay"].isna() | df["allowed_days"].isna(), "paid_late"
] = pd.NA
print("\nDERIVED COLUMNS:")
print(df[[
    "invoice_date",
    "month_name",
    "payment_terms",
    "days_to_pay",
    "allowed_days",
    "paid_late"
]].head(10))

# ==========================================
# ── 4. DESCRIPTIVE SUMMARY ──
# ==========================================

print("\nDESCRIPTIVE SUMMARY:")
print("Invoices after cleaning:", len(df))
print("Number of vendors:", df["vendor"].nunique())
print("Date range:", df["invoice_date"].min(), "to", df["invoice_date"].max())
# What I notice
print("\nDescriptive stats (clean):")
print(df[["amount", "days_to_pay"]].describe())
# What I notice
print("\nSpend by expense category:")
print(df.groupby("expense_category")["amount"].sum().sort_values(ascending=False))
# What I notice
print("\nSpend by department:")
print(df.groupby("department")["amount"].sum().sort_values(ascending=False))
# What I notice
print(f"\nOverall late payment rate: {df['paid_late'].mean():.1%}")
# What I notice

# ==========================================
# ── 5. BUSINESS QUESTION 1 ──
# ==========================================

# Question 1: Which vendors and payment terms have the highest rate of late payments?
# Reason: Analyzing late payments helps accountants to identify problems with payment processing and vendor management.
# I find this question interesting because it dives into how the company might handle relationships with different
# vendors.

# Showing invoice counts with late_payment rates
# Reason: Prevents small samples from being misleading
vendor_analysis = df.groupby("vendor").agg(
    total_invoices=("paid_late", "count"),
    late_invoices=("paid_late", "sum"),
    late_rate=("paid_late", "mean")
).sort_values("late_rate", ascending=False)
terms_analysis = df.groupby("payment_terms").agg(
    total_invoices=("paid_late", "count"),
    late_invoices=("paid_late", "sum"),
    late_rate=("paid_late", "mean")
).sort_values("late_rate", ascending=False)
print("\nLate payment analysis by vendor:")
print(vendor_analysis)
print("\nLate payment analysis by payment terms:")
print(terms_analysis)

# ── CHART 1: LATE PAYMENTS BY VENDORS ──

vendor_chart = vendor_analysis["late_rate"].dropna().sort_values(ascending=True)
plt.figure(figsize=(10,7))
plt.barh(
    vendor_chart.index,
    vendor_chart * 100,
    color="#406E8E"
)
plt.title("Late Payment Rate by Vendor")
plt.xlabel("Invoices Paid Late (%)")
plt.ylabel("Vendor")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "question_1_late_payments.png", 
            dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Interpretation: Suncoast Travel Group had the highest late payment rate at about 66%.

# Late payment rates by payment term
terms_chart = terms_analysis.sort_values("late_rate", ascending=True)
plt.figure(figsize=(9, 5))
plt.barh(
    terms_chart.index,
    terms_chart["late_rate"] * 100,
    color="#6B9AC4"
)
plt.title("Late Payment Rate by Payment Terms")
plt.xlabel("Late Payment Rate (%)")
plt.ylabel("Payment Terms")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "question_1_payment_terms.png",
            dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Interpretation: Net 15 invoices had a late payment rate of 50%, which is about 23% above Net 30 (28%) and Net 60 (25%)

# ==========================================
# ── 6. BUSINESS QUESTION 2 ──
# ==========================================

# Question 2: Which departments spend the most money, and which expense categories contribute the most?
# Reason: This question relates to expense tracking, budgeting, cost allocation, and financial controls.
# I find this intriguing because it lets me look at both who is spending money, and what they're spending on.

dept_total = df.groupby("department")["amount"].sum().sort_values(ascending=False)
dept_share = dept_total / dept_total.sum() * 100
category_total = df.groupby("expense_category")["amount"].sum().sort_values(ascending=False)
category_share = category_total / category_total.sum() * 100
dept_by_category = df.pivot_table(
    index="department",
    columns="expense_category",
    values="amount",
    aggfunc="sum",
    fill_value=0
).loc[dept_total.index]
print("\nSpend by department ($):")
print(dept_total.round(2))
print("\nShare of total spend by department (%):")
print(dept_share.round(1))
print("\nShare of total spend by category (%):")
print(category_share.round(1))
print("\nDepartment x category ($):")
print(dept_by_category.round(0))

# ── CHART 2: SPENDING BY DEPARTMENT AND CATEGORY ──

# Sort spending from lowest to highest
dept_chart = dept_total.sort_values(ascending=True)
category_chart = category_total.sort_values(ascending=True)
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
# Spending by Department
axes[0].barh(dept_chart.index, dept_chart.values, color="#23395B")
axes[0].set_title("Net Spending by Department")
axes[0].set_xlabel("Net Spending ($)")
axes[0].set_ylabel("Department")
axes[0].invert_yaxis()
# Spending by Expense Category
axes[1].barh(category_chart.index, category_chart.values, color="#6B9AC4")
axes[1].set_title("Net Spending by Expense Category")
axes[1].set_xlabel("Net Spending ($)")
axes[1].set_ylabel("Expense Category")
axes[1].invert_yaxis()
# Overall Title
fig.suptitle("Company Spending Breakdown", fontsize=16)
plt.tight_layout()
# Save Chart
plt.savefig(CHARTS_DIR / "question_2_spending_breakdown.png", 
            dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Interpretation: Information Technology accounted for about $4.9M in spending, which is about 70% above the average department.
# Software was the largest expense category at about $6.1M, which is about 140% above the average category.

# ==========================================
# ── 7. BUSINESS QUESTION 3 ──
# ==========================================

# Question 3: How does company spending change throughout the year?
# Reason: Involves budgeting, financial forecast, cash-flow management, and planning.
# I find this interesting because of how visually satisfying it is to see an entire year unfold on one graph.

# Only invoices with valid dates can be included
dated = df.dropna(subset=["invoice_date"])
print("\nInvoices left out of Q3 (no valid date):", len(df) - len(dated))
# Order by month number so the months stay in calendar order
monthly = dated.groupby("month").agg(
    total_spend=("amount", "sum"), 
    invoice_count=("amount", "count"),
    avg_invoice=("amount", "mean")
)
# Include all 12 months, even if a month has no invoices
monthly = monthly.reindex(range(1, 13), fill_value=0)
monthly.loc[monthly["invoice_count"] == 0, "avg_invoice"] = pd.NA
monthly["month_name"] = monthly.index.map(lambda month: calendar.month_name[month])
monthly = monthly.set_index("month_name")
# Calculate average monthly spending
avg_month = monthly["total_spend"].mean()
monthly["pct_vs_avg"] = (monthly["total_spend"] / avg_month - 1) * 100
print("\nMonthly spend summary:")
print(monthly.round(2))
print(f"\nAverage monthly spend: ${avg_month:,.2f}")
print("Highest month:", monthly["total_spend"].idxmax())
print("Lowest month:", monthly["total_spend"].idxmin())

# ── CHART 3: MONTHLY SPENDING ──

plt.figure(figsize=(11, 6))
plt.plot(
    monthly.index, 
    monthly["total_spend"],
    marker="o",
    linewidth=2,
    color="#23395B",
    markerfacecolor="#D9A441",
    markeredgecolor="#23395B"
)
plt.title("Monthly Company Spending in 2025")
plt.xlabel("Month")
plt.ylabel("Net Spending ($)")
plt.xticks(rotation=45)
plt.tight_layout()
# Save the chart
plt.savefig(CHARTS_DIR / "question_3_monthly_spending.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Interpretation: January had the highest spending of about $2.8M, which is about 70% above the average month rate of $1.65M.
# July had the lowest spending of about $1.25M, which is about 25% below the average month rate.

# ==========================================
# ── 8. SAVE CLEAN DATA ──
# ==========================================

df.to_csv(DATA_FILE.parent / "clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")