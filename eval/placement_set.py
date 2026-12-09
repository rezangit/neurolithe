#!/usr/bin/env python3
"""Write eval/placement.json: an invented personal archive for scoring LTM
placement (`neurolithe eval-placement`).

The spine mirrors a typical personal setup: short branch labels with a
one-line description, several of them overlapping (health vs insurance,
vehicles vs insurance, home vs money). Each branch also lists a few generic
`examples` (kinds of documents it holds), written before the documents and
independently of them. Documents are summaries in the style the summarizer
produces, about one invented person (Maya Lindqvist) and invented
businesses; like real summaries, titled ones carry the issuer's address and
contact details and the account holder's home address (`realistic`), the
boilerplate that pulls documents toward a branch about the residence. `branches` lists every acceptable home; "inbox" means filing
nowhere is also right (nothing on the spine really fits).
"""
import json
import pathlib

SPINE = [
    ("work", "Work, employer, projects, career, and colleagues.",
     ["employment contract or offer letter", "payslip or pay statement",
      "performance review", "project notes from work", "letter from an employer"]),
    ("learning", "Study, courses, skills, certifications, and reading.",
     ["course enrolment confirmation", "certificate of completion",
      "transcript of grades", "tuition receipt", "notes on a book"]),
    ("money", "Finances, banking, investing, tax, and statements.",
     ["bank account statement", "credit card statement", "investment or pension statement",
      "income tax return or assessment", "loan or mortgage statement"]),
    ("health", "Medical, dental, prescriptions, and wellness.",
     ["doctor or clinic visit summary", "prescription or pharmacy receipt",
      "lab test results", "dental treatment invoice", "hospital bill"]),
    ("home", "Residence, rent or mortgage, building, utilities, and repairs.",
     ["rental or tenancy agreement", "electricity, gas or water bill",
      "building or strata notice", "repair or maintenance invoice for the home",
      "property tax notice"]),
    ("vehicles", "Cars, registration, and maintenance.",
     ["vehicle registration or licence", "car service or repair invoice",
      "vehicle purchase or lease agreement", "parking or traffic ticket", "tire change receipt"]),
    ("insurance", "Insurance policies and claims.",
     ["insurance policy declaration", "insurance renewal notice", "insurance claim form",
      "claim settlement letter", "travel or life insurance certificate"]),
    ("family", "Family, relationships, children, and personal correspondence.",
     ["letter or card from a relative", "school report for a child",
      "daycare or school enrolment", "wedding or birth announcement", "family event plans"]),
    ("admin", "Government, legal, identity, accounts, and official letters.",
     ["passport or identity card", "government benefit letter", "census or survey letter",
      "business registration", "legal notice or contract"]),
    ("travel", "Trips, bookings, tickets, and itineraries.",
     ["flight booking confirmation", "hotel reservation", "train or bus ticket",
      "travel itinerary", "car rental agreement for a trip"]),
]

# (text, acceptable branches)
DOCS = [
    # work
    ("**Offer of Employment — Brightline Analytics**\nMaya Lindqvist is offered the role of Data Analyst starting 3 March 2025, base salary 78,000 per year, three weeks' vacation, benefits after a 90-day probation period. Signed by the hiring manager.", ["work"]),
    ("**Pay Statement — Brightline Analytics, period ending 15 May 2025**\nGross pay 3,250.00; income tax 612.40; pension contribution 162.50; employment insurance 52.00; net pay 2,423.10. Year-to-date gross 29,250.00.", ["work", "money"]),
    ("**Annual Performance Review 2025**\nManager feedback for Maya Lindqvist: strong delivery on the churn dashboard, mentoring two new hires; goals for next year include leading the forecasting project. Rating: exceeds expectations.", ["work"]),
    ("Meeting notes: quarterly planning for the Harbor project. Decisions: move the data warehouse migration to Q3, hire a second engineer, weekly status on Thursdays. Action items for Maya: draft the migration plan.", ["work"]),
    ("**Record of Employment — Coastal Freight Ltd.**\nLast day worked 28 February 2025, reason: quit. Insurable hours 1,820, insurable earnings 54,600. Issued to Maya Lindqvist.", ["work", "admin"]),
    ("**Reference letter** from Tom Okafor, team lead at Coastal Freight, describing Maya as a reliable analyst who automated the monthly shipping reports.", ["work"]),
    # learning
    ("**Enrolment Confirmation — Riverton Community College**\nCourse: Introduction to Machine Learning (CS-210), evenings, 15 September to 8 December 2025. Tuition 640.00 paid by credit card.", ["learning"]),
    ("**Certificate of Completion** — Maya Lindqvist has completed 'Advanced SQL for Analysts' (24 hours) offered online by Dataworks Academy, issued 12 June 2025.", ["learning"]),
    ("Official transcript, Riverton University, Bachelor of Science in Statistics: GPA 3.6, courses include probability, regression, time series and survey methods. Degree conferred 2019.", ["learning"]),
    ("Reading notes on 'Thinking in Systems': feedback loops, stocks and flows, leverage points; ideas to apply when planning the household budget.", ["learning"]),
    ("**Tuition fee receipt (T2202)** — Riverton Community College, eligible tuition fees 640.00 for 2025, months part-time 4.", ["learning", "money"]),
    ("Spanish language course, level A2, weekly lessons at the Lingua Centre; attendance record and teacher comments: good progress in listening, needs practice with past tenses.", ["learning"]),
    # money
    ("**Monthly Statement — Northern Savings Bank, chequing account**\nOpening balance 4,210.55; deposits 3,980.00 (payroll); withdrawals 3,512.20 including rent, groceries and card payments; closing balance 4,678.35.", ["money"]),
    ("**Credit Card Statement — Maple Rewards Visa**\nStatement date 20 April 2025, new balance 1,284.67, minimum payment 25.00 due 15 May. Purchases at grocery stores, a gas station and an online bookshop.", ["money"]),
    ("**Annual Pension Statement — Summit Group Retirement Plan**\nMember: Maya Lindqvist. Employee contributions 1,950.00, employer match 1,950.00, investment return 6.2%, total balance 18,402.11 as of 31 December 2024.", ["money"]),
    ("**Notice of Assessment 2024 — Revenue Agency**\nTotal income 71,300; tax deducted 13,880; refund 642.18 deposited to the bank account on file. RRSP deduction limit for 2025: 12,834.", ["money", "admin"]),
    ("**Investment account statement — Clearwater Brokerage TFSA**\nHoldings: index ETFs and a bond fund; market value 22,515.30; contributions this year 3,000.00; unrealized gain 1,104.80.", ["money"]),
    ("**Mortgage pre-approval** from Northern Savings Bank: up to 450,000 at 4.79% fixed for 5 years, valid 120 days, subject to property appraisal.", ["money", "home"]),
    ("Education savings plan application for Leo Lindqvist (child), opened at Northern Savings Bank with a 500.00 initial deposit; government grant to be requested.", ["money", "family"]),
    ("**Personal loan agreement** — Northern Savings Bank lends 8,000.00 to Maya Lindqvist at 7.5% over 36 months; monthly payment 248.86.", ["money"]),
    # health
    ("**Clinic Visit Summary — Riverside Family Practice**\nPatient: Maya Lindqvist. Reason: persistent cough for three weeks. Assessment: post-viral cough, no signs of pneumonia. Plan: inhaler as needed, follow up in two weeks if no improvement.", ["health"]),
    ("**Receipt — Harbor Pharmacy**\nPrescription: amoxicillin 500 mg, 21 capsules; dispensing fee 11.99; drug cost 9.45; paid by debit. Patient Leo Lindqvist.", ["health"]),
    ("**Laboratory Report — Coastline Medical Labs**\nComplete blood count and lipid panel for Maya Lindqvist: LDL cholesterol 3.1 mmol/L (slightly high), other values within normal range.", ["health"]),
    ("**Invoice — Bright Smile Dental**\nCleaning, scaling and two bitewing X-rays for Maya Lindqvist; total 312.00; insurance portion 249.60; patient paid 62.40.", ["health"]),
    ("**Ambulance Service Invoice — Provincial Emergency Health Services**\nTransport from home to Riverton General Hospital on 9 January 2025; patient fee 80.00, due within 30 days.", ["health"]),
    ("**Hospital Bill — Riverton General Hospital**\nEmergency department visit, non-resident rate not applicable; charge for crutches 45.00; patient Maya Lindqvist.", ["health"]),
    ("**Physiotherapy treatment plan** — Lakeside Physio: six sessions for a sprained ankle, home exercises for balance and strength, reassessment after three weeks.", ["health"]),
    ("Eye exam results from ClearView Optometry: mild myopia in both eyes, new glasses prescription, next exam in two years.", ["health"]),
    ("**Vaccination record** for Leo Lindqvist: measles, mumps and rubella second dose given 4 April 2025 at the Riverton public health unit.", ["health", "family"]),
    ("**Prenatal screening report — GenetiCare Labs**\nNon-invasive prenatal test for Maya Lindqvist: low risk for the screened conditions; results reviewed with the midwife.", ["health"]),
    # home
    ("**Residential Tenancy Agreement**\nLandlord: Parkview Rentals Ltd. Tenant: Maya Lindqvist. Unit 4B, 88 Cedar Street, Riverton. Monthly rent 2,150.00, security deposit 1,075.00, fixed term ending 31 July 2026.", ["home"]),
    ("**Electricity Bill — Riverton Hydro**\nAccount for 88 Cedar Street, unit 4B; billing period 61 days; consumption 612 kWh; amount due 118.44 by 22 May.", ["home"]),
    ("**Building notice — Parkview Rentals**\nWater will be shut off on Tuesday 10–14 for pipe repairs; elevator maintenance scheduled next week; please move bicycles from the hallway.", ["home"]),
    ("**Invoice — QuickFix Plumbing**\nReplaced kitchen faucet and cleared bathroom drain at 88 Cedar Street; parts 142.00, labour 180.00, total with tax 361.64.", ["home"]),
    ("**Property Tax Notice — City of Riverton**\nRoll number 0042-118; assessed value 612,000; total taxes 2,894.55 due 2 July; homeowner grant may reduce the amount.", ["home", "money"]),
    ("**Move-in condition inspection report** for unit 4B: minor scratches on the living room floor, one cracked bathroom tile, all appliances working; signed by tenant and landlord.", ["home"]),
    ("Internet service agreement with Swiftlink: 500 Mbps plan at 75.00 per month for 24 months, router rental included, installed at 88 Cedar Street.", ["home"]),
    ("**Security deposit return** — Parkview Rentals returns 1,025.00 of the 1,075.00 deposit for the previous apartment, 50.00 kept for carpet cleaning.", ["home"]),
    ("**Home inspection report** for 17 Birch Lane (house under consideration): roof has about five years of life left, furnace replaced 2018, minor moisture in the basement.", ["home"]),
    # vehicles
    ("**Vehicle Registration and Licence** — 2019 Honda Civic, plate RXT 482, registered owner Maya Lindqvist, valid until 14 March 2026.", ["vehicles", "admin"]),
    ("**Service Invoice — Northgate Motors**\nOil change, tire rotation and cabin air filter for the 2019 Honda Civic at 48,210 km; total 189.70.", ["vehicles"]),
    ("**Vehicle Purchase Agreement** — Northgate Motors sells a used 2019 Honda Civic to Maya Lindqvist for 19,900 plus taxes, trade-in of a 2011 Mazda3 valued at 2,500.", ["vehicles"]),
    ("**Parking violation notice** — City of Riverton: vehicle RXT 482 parked in a loading zone on Main Street, fine 60.00, reduced to 45.00 if paid within 14 days.", ["vehicles"]),
    ("Receipt from Tread Masters: winter tires mounted and balanced, summer tires stored for the season; 120.00.", ["vehicles"]),
    ("**Car loan statement** — Northgate Auto Finance, balance 11,420.18, next payment 312.00 due 1 June.", ["vehicles", "money"]),
    ("**Fuel receipt** — Coastal Gas station, 38.2 litres regular, 61.50, pump 4.", ["vehicles", "money", "inbox"]),
    # insurance
    ("**Auto Insurance Certificate — Provincial Auto Insurer**\nPolicy for the 2019 Honda Civic, third-party liability 2,000,000, collision deductible 500, comprehensive deductible 300; term 15 March 2025 to 14 March 2026; premium 1,642.00.", ["insurance", "vehicles"]),
    ("**Tenant Insurance Policy Declaration — Evergreen Mutual**\nContents coverage 40,000, personal liability 2,000,000, additional living expenses included; premium 22.50 per month; address 88 Cedar Street.", ["insurance", "home"]),
    ("**Extended Health Claim Form — Summit Life**\nClaim for physiotherapy sessions and prescription glasses; plan member Maya Lindqvist; total claimed 540.00.", ["insurance", "health"]),
    ("**Claim settlement letter — Evergreen Mutual**\nWater damage claim for the kitchen at unit 4B approved; payment 1,830.00 after deductible, cheque enclosed.", ["insurance", "home"]),
    ("**Travel medical insurance certificate** — Globetrot Insurance, coverage 5,000,000 for trips up to 15 days, valid 1 June 2025 to 31 May 2026.", ["insurance", "travel"]),
    ("**Life insurance policy summary** — Summit Life term-20 policy, death benefit 500,000, beneficiary Leo Lindqvist, monthly premium 31.80.", ["insurance"]),
    ("**Insurance renewal notice** — Evergreen Mutual tenant policy renews on 1 September; premium increases to 24.10 per month; no action needed to keep coverage.", ["insurance", "home"]),
    ("**Dental claim form** — standard dental claim submitted to Summit Life for the cleaning at Bright Smile Dental, amount 312.00.", ["insurance", "health"]),
    # family
    ("Birthday card from Grandma Ingrid to Leo: 'Happy 7th birthday, I can't wait to see you at the lake this summer' with a drawing of a sailboat.", ["family"]),
    ("**School report card — Maplewood Elementary, Grade 2**\nStudent: Leo Lindqvist. Reading: meeting expectations; mathematics: exceeding; teacher comment: curious and kind with classmates.", ["family"]),
    ("**Daycare enrolment** — Little Acorns Daycare confirms a full-time spot for Leo starting September; monthly fee 1,150.00 before subsidy.", ["family"]),
    ("Wedding invitation: Erik Lindqvist and Sara Novak request the pleasure of your company on 14 June 2025 at Pine Lake Lodge; RSVP by 1 May.", ["family"]),
    ("Letter from cousin Anja about her move to a new city, her new job at a library, and plans to visit Maya and Leo in the autumn.", ["family"]),
    ("Notes for planning Leo's 7th birthday party: dinosaur theme, 12 guests, cake from the corner bakery, games in the park, send invitations two weeks ahead.", ["family"]),
    ("**Summer camp registration** — Riverton Parks day camp for Leo Lindqvist, weeks of 7 and 14 July, fee 380.00 paid.", ["family"]),
    # admin
    ("**Passport** — Maya Lindqvist, issued 2 February 2021, expires 2 February 2031; place of birth Riverton.", ["admin", "travel"]),
    ("**Census notice** — the national statistics office asks the household at 88 Cedar Street to complete the 2026 census online with the enclosed access code.", ["admin"]),
    ("**Government benefit letter** — Child Benefit for Leo Lindqvist: monthly payment 562.08 from July 2025 to June 2026, based on 2024 family income.", ["admin", "family", "money"]),
    ("**Business registration** — sole proprietorship 'Lindqvist Data Consulting' registered with the provincial registry on 5 May 2025.", ["admin", "work"]),
    ("**Notice from the Medical Services Plan** — enrolment confirmed for Maya and Leo Lindqvist; coverage begins 1 April 2025; personal health numbers enclosed.", ["admin", "health"]),
    ("Certified translation of a birth certificate for Maya Lindqvist from Swedish to English, stamped by a certified translator.", ["admin"]),
    ("**Jury summons** — Maya Lindqvist is summoned to attend the Riverton courthouse on 9 September 2025 for jury selection.", ["admin"]),
    ("**Statutory declaration** of common-law status signed before a notary public, for use with the benefits office.", ["admin"]),
    # travel
    ("**Flight Booking Confirmation — SkyNorth Airlines**\nRiverton to Lisbon via Toronto, 12–26 August 2025, two passengers (Maya and Leo Lindqvist), economy, booking reference QX7P2L, total 2,318.40.", ["travel"]),
    ("**Hotel reservation — Casa Azul, Lisbon**\nFamily room, 12 nights from 13 August, breakfast included, free cancellation until 5 August, total 1,560.00 EUR.", ["travel"]),
    ("Itinerary for the Lisbon trip: day trips to Sintra and Cascais, aquarium for Leo, a fado evening, train to Porto for two nights.", ["travel"]),
    ("**Train ticket** — Lisbon to Porto, 20 August 2025, 09:00, coach 4 seats 21–22, 2 adults/child fare 58.40.", ["travel"]),
    ("**Car rental agreement — DriveAway Lisbon**\nCompact car, pick-up 21 August at Porto station, return 23 August, full insurance, total 164.00.", ["travel", "vehicles"]),
    ("**Boarding pass** — SkyNorth flight SN 812 Toronto to Lisbon, seat 23C, boarding 19:40, gate D12.", ["travel"]),
    # receipts and shopping: money, or nothing on the spine
    ("**Receipt — FreshMart, store #214**\nGroceries: milk, eggs, bread, apples, chicken thighs, rice, yogurt; subtotal 64.37; tax 0.00; paid by Maple Rewards Visa.", ["money", "inbox"]),
    ("**Receipt — Bluebird Café**\nTwo flat whites, one croissant, one muffin; total 17.85 including tip.", ["money", "inbox"]),
    ("**Order confirmation — Trailhead Outfitters online**\nRain jacket (women's M) and kids' hiking boots (size 1); total 214.90; shipping to 88 Cedar Street in 3–5 days.", ["money", "inbox"]),
    ("**Restaurant receipt — The Olive Branch**\nDinner for two: pasta, risotto, two lemonades, dessert; subtotal 68.00; tip 12.00; total 85.40.", ["money", "inbox"]),
    ("**Receipt — HomeBase Hardware**\nLight bulbs, picture hooks, a cordless drill and extension cord; total 138.21.", ["home", "money", "inbox"]),
    ("**Electronics purchase — CircuitHub**\nLaptop 14-inch, 16 GB RAM, with two-year extended warranty; total 1,349.99; receipt for warranty claims.", ["money", "inbox"]),
    ("**Receipt — Corner Bakery**\nChocolate birthday cake with dinosaur decoration, 45.00, pick-up Saturday.", ["family", "money", "inbox"]),
    ("**Gym membership agreement — PulseFit**\nMonthly membership 49.00, 12-month term, cancellation with 30 days' notice; access to classes and pool.", ["health", "money", "inbox"]),
    ("**Donation receipt** — Riverton Food Bank acknowledges a gift of 150.00 from Maya Lindqvist; official receipt for income tax purposes.", ["money"]),
    ("**Phone bill — Telwave Mobile**\nPlan 45.00 per month with 50 GB data; roaming charges 30.00 for Portugal; total due 82.35.", ["money", "home", "inbox"]),
]


HOME = "Maya Lindqvist, 88 Cedar Street, Unit 4B, Riverton, RV 2K4"
STREETS = ["Harbour Road", "Main Street", "Elm Avenue", "Station Square", "Lakeview Drive",
           "King Street", "Market Lane", "Pine Crescent", "Bay Street", "Hillside Road"]


def realistic(i, text):
    """Dress a titled summary the way the summarizer writes real ones: the
    issuer's address and contact details, the account holder's home address
    and reference numbers around the content. Untitled notes and letters
    stay as they are."""
    if not text.startswith("**"):
        return text
    title, _, body = text.partition("\n")
    issuer = title.strip("*").split("—")[-1].strip() if "—" in title else "the issuer"
    street = STREETS[i % len(STREETS)]
    lines = [
        title,
        "",
        f"- **Issuer:** {issuer}, {100 + 17 * i} {street}, Riverton, RV {i % 9}L{(i * 7) % 10}; "
        f"phone 555-{2000 + 37 * i:04}; email info{i}@example.com",
        f"- **Account holder / billed to:** {HOME}",
        f"- **Reference number:** {48213 + 911 * i}-{i:03}; date of issue {1 + i % 28} "
        f"{['January','March','May','July','September','November'][i % 6]} 2025",
        "",
        body or text,
    ]
    return "\n".join(lines)


def main():
    spine = [{"path": p, "description": d, "examples": ex} for p, d, ex in SPINE]
    paths = {p for p, _, _ in SPINE} | {"inbox"}
    docs = []
    for i, (text, branches) in enumerate(DOCS, 1):
        assert set(branches) <= paths, branches
        docs.append({"id": f"d{i:03}", "text": realistic(i, text), "branches": branches})
    out = {"name": "maya-archive", "spine": spine, "documents": docs}
    path = pathlib.Path(__file__).with_name("placement.json")
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(docs)} documents, {len(spine)} branches -> {path}")


if __name__ == "__main__":
    main()
