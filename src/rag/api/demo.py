"""Demo mode: realistic fictional data so the app can be tried right away, with no paid services.

Everything here is made up ("Orbit Outfitters", a fictional shop). Demo mode only runs on localhost with an offline
embedder; the demo accounts and their well-known passwords exist only there.
"""

from __future__ import annotations

import io
import random
from datetime import date, timedelta

from rag.api import auth
from rag.api.db import AppDB
from rag.api.uploads import UploadManager

DEMO_USERS = [
    ("admin@demo.local", "Dana Admin", "demo-admin-2026", "admin"),
    ("alice@demo.local", "Alice", "demo-pass-2026", "user"),
    ("bob@demo.local", "Bob", "demo-pass-2026", "user"),
]

HANDBOOK = """# Employee Handbook

## Working hours and remote work

Core hours are 10:00 to 15:00 local time. Outside core hours people choose their own schedule. Remote work is \
allowed up to four days a week; every employee is expected in the office on Wednesdays for team planning. Working \
from another country for more than 20 days a year needs written approval from People Operations because of tax and \
insurance rules.

## Paid time off

Full-time employees receive 25 days of paid leave per calendar year plus public holidays. Up to 5 unused days carry \
over until 31 March of the next year; the rest expire. Leave of three or more consecutive days must be requested at \
least two weeks ahead in the HR portal. Sick leave is not deducted from paid leave; a doctor's note is required after \
three consecutive sick days.

## Parental leave

Primary caregivers receive 20 weeks of fully paid parental leave, secondary caregivers 8 weeks. Leave can be taken \
in up to two blocks within the first 12 months after birth or adoption.

## Expenses

Travel must be booked through the company travel portal. Meals while travelling are reimbursed up to 60 EUR per \
day. Any single expense above 250 EUR needs manager approval before it is incurred. Receipts must be uploaded within \
30 days; later claims are paid only with director approval.

## Equipment

Every employee gets a laptop and a monitor. Laptops are replaced after 36 months. Lost or stolen equipment must be \
reported to IT within 24 hours.
"""

REFUNDS = """# Refund and Returns Policy

## Physical goods

Physical goods can be returned within 45 days of delivery for a full refund, provided they are unused and in the \
original packaging. Return shipping is free for defective items and costs 6.90 EUR otherwise. Refunds are issued to \
the original payment method within 5 business days after the warehouse receives the parcel.

## Digital goods

Digital downloads are refundable within 14 days if they have not been downloaded. Once a licence key has been \
redeemed it cannot be refunded.

## Exceptions

Personalised items, gift cards and perishable goods cannot be returned. Items damaged by misuse are not covered. \
Orders above 2,000 EUR need manager approval before a refund over 500 EUR is released.

## Escalation

If a customer disputes a refund decision, support escalates to the Customer Experience lead, who answers within two \
business days. Chargebacks are handled by Finance, not by support.
"""

SECURITY = """# Information Security Policy

## Passwords and access

Passwords must be at least 14 characters and are stored only in the company password manager. Multi-factor \
authentication is mandatory for email, the code host and the cloud console. Access is granted on a least-privilege \
basis and reviewed every quarter by the system owner.

## Incident response

Any suspected incident must be reported to security@orbit.example within one hour of discovery. The on-call security \
engineer acknowledges within 30 minutes. Severity 1 incidents (customer data exposure) trigger the incident bridge \
and a customer notification within 72 hours as required by law.

## Data classification

Data is classified as Public, Internal, Confidential or Restricted. Restricted data (payment data, health data, \
credentials) must be encrypted at rest and in transit and may never be copied to personal devices or pasted into \
external tools.
"""

PRODUCTS_FAQ = """# Product FAQ

## How long does shipping take?

Standard shipping takes 3 to 5 business days within the EU and 7 to 12 business days for the rest of the world. \
Express shipping (1 to 2 business days) is available in 14 EU countries for 12.90 EUR.

## Do you offer a warranty?

All electronics carry a 24 month warranty. Outdoor gear carries a 5 year warranty against manufacturing defects. \
Normal wear and tear is not covered.

## Can I change my order after paying?

Orders can be changed or cancelled within 60 minutes of purchase from the order page. After that, warehouse picking \
has started and the order can only be returned once delivered.
"""

COMPENSATION = """# Compensation Bands (HR only)

| Level | Title | Annual band (EUR) |
|---|---|---|
| L3 | Engineer | 55,000 - 72,000 |
| L4 | Senior Engineer | 70,000 - 92,000 |
| L5 | Staff Engineer | 90,000 - 118,000 |

Salary reviews happen every April. Bonus targets are 8 percent for L3 to L4 and 12 percent for L5. This is a private \
file: only its owner can see it.
"""

DOCS = [("employee-handbook.md", HANDBOOK), ("refund-policy.md", REFUNDS), ("security-policy.md", SECURITY),
        ("product-faq.md", PRODUCTS_FAQ)]
BOB_PRIVATE = [("compensation-bands.md", COMPENSATION)]  # a PERSONAL file: only Bob can see or search it


def orders_csv(seed: int = 7, customers: int = 40, rows: int = 600) -> tuple[str, str, str]:
    """(customers.csv, products.csv, orders.csv) with consistent keys so the three can be joined."""
    rnd = random.Random(seed)
    countries = ["DE", "FR", "NL", "ES", "IT", "SE", "PL"]
    first = ["Anna", "Ben", "Chloe", "Dmitri", "Elena", "Farid", "Greta", "Hugo", "Ines", "Jonas"]
    last = ["Meyer", "Dubois", "Visser", "Garcia", "Rossi", "Berg", "Nowak", "Keller", "Silva", "Lang"]
    cust = ["customer_id,name,country,tier"]
    for i in range(1, customers + 1):
        cust.append(f"C{i:03d},{rnd.choice(first)} {rnd.choice(last)},{rnd.choice(countries)},"
                    f"{rnd.choice(['standard', 'standard', 'plus', 'pro'])}")
    products = [("P100", "Trail Backpack 30L", "outdoor", 89.0), ("P101", "Insulated Bottle", "outdoor", 24.5),
                ("P102", "Headlamp Pro", "outdoor", 39.9), ("P200", "Wireless Earbuds", "electronics", 79.0),
                ("P201", "Power Bank 20k", "electronics", 45.0), ("P202", "Smart Watch S2", "electronics", 199.0),
                ("P300", "Merino Base Layer", "apparel", 64.0), ("P301", "Rain Shell Jacket", "apparel", 139.0)]
    prod = ["product_id,product_name,category,unit_price"] + [f"{a},{b},{c},{d}" for a, b, c, d in products]
    start = date(2025, 1, 1)
    orders = ["order_id,customer_id,product_id,quantity,order_date,status"]
    for i in range(1, rows + 1):
        p = rnd.choice(products)
        status = rnd.choices(["delivered", "shipped", "refunded", "cancelled"], [70, 12, 12, 6])[0]
        orders.append(f"O{i:05d},C{rnd.randint(1, customers):03d},{p[0]},{rnd.randint(1, 4)},"
                      f"{(start + timedelta(days=rnd.randint(0, 540))).isoformat()},{status}")
    return "\n".join(cust) + "\n", "\n".join(prod) + "\n", "\n".join(orders) + "\n"


def seed(db: AppDB, mgr: UploadManager) -> None:
    """Create the demo accounts and company documents (only what is missing, so restarts are cheap)."""
    for email, name, password, role in DEMO_USERS:
        if db.user_by_email(email) is None:
            db.add_user(email, name, auth.hash_password(password), role)
    admin = db.user_by_email("admin@demo.local")
    if admin is None:
        return
    have = {(u["space"], u["filename"]) for u in db.uploads()}
    files = [(n, t.encode()) for n, t in DOCS]
    c, p, o = orders_csv()
    files += [("customers.csv", c.encode()), ("products.csv", p.encode()), ("orders.csv", o.encode())]
    for name, data in files:
        if ("company", name) not in have:
            mgr.save(name, io.BytesIO(data), space="company", user_id=admin[0].id)
    bob = db.user_by_email("bob@demo.local")
    if bob is not None:
        for name, text in BOB_PRIVATE:
            if ("personal", name) not in have:
                mgr.save(name, io.BytesIO(text.encode()), space="personal", user_id=bob[0].id)
