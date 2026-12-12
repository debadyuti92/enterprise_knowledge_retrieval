"""Ground-truth fact table for the synthetic insurance corpus.

Each fact has a current value (2025 wording) and a superseded value (2023 wording).
The generator writes facts into documents and tickets. The golden-set builder uses
the same table as ground truth, so expected answers are known exactly.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    key: str          # stable id, e.g. "auto.excess"
    label: str        # human label used in questions
    clause: str       # clause number in the policy text
    current: str      # value in the 2025 policy
    superseded: str   # value in the 2023 policy (stale trap)


@dataclass(frozen=True)
class Product:
    slug: str
    name: str
    form_current: str     # exact form ID of the 2025 policy
    form_superseded: str  # exact form ID of the 2023 policy
    facts: tuple
    riders: tuple         # tuples of (rider_form_id, rider_title, Fact)


PRODUCTS = (
    Product(
        slug="auto", name="Motor Insurance",
        form_current="AUT-2025-0417", form_superseded="AUT-2023-0112",
        facts=(
            Fact("auto.excess", "standard excess", "3.1", "£250", "£300"),
            Fact("auto.waiting", "waiting period", "2.4", "14 days", "21 days"),
            Fact("auto.notify", "claim notification deadline", "6.2", "30 days", "14 days"),
            Fact("auto.windscreen", "windscreen excess", "3.4", "£75", "£100"),
            Fact("auto.cancel", "cancellation notice period", "9.1", "14 days", "30 days"),
            Fact("auto.courtesy", "courtesy car entitlement", "7.3", "3 days", "5 days"),
        ),
        riders=(("AUT-END-2025-07", "Young driver extension",
                 Fact("auto.young_driver", "young driver excess surcharge", "2.1", "£100", "£100")),),
    ),
    Product(
        slug="home", name="Home Insurance",
        form_current="HOM-2025-0233", form_superseded="HOM-2023-0090",
        facts=(
            Fact("home.excess", "standard excess", "3.1", "£150", "£200"),
            Fact("home.waiting", "waiting period", "2.4", "30 days", "14 days"),
            Fact("home.notify", "claim notification deadline", "6.2", "14 days", "7 days"),
            Fact("home.flood", "flood excess", "3.5", "£500", "£750"),
            Fact("home.cancel", "cancellation notice period", "9.1", "30 days", "60 days"),
            Fact("home.alt_accom", "alternative accommodation limit", "5.2", "£1,500", "£1,000"),
        ),
        riders=(("HOM-END-2025-03", "Home business equipment",
                 Fact("home.business", "business equipment limit", "2.3", "£2,000", "£2,000")),),
    ),
    Product(
        slug="health", name="Health Insurance",
        form_current="HLT-2025-0871", form_superseded="HLT-2023-0410",
        facts=(
            Fact("health.excess", "annual excess", "3.1", "£100", "£150"),
            Fact("health.waiting", "pre-existing condition waiting period", "2.4", "12 months", "24 months"),
            Fact("health.notify", "claim submission deadline", "6.2", "90 days", "60 days"),
            Fact("health.physio", "physiotherapy annual limit", "4.6", "12 sessions", "8 sessions"),
            Fact("health.cancel", "cancellation notice period", "9.1", "30 days", "60 days"),
        ),
        riders=(("HLT-END-2025-02", "Dental add-on",
                 Fact("health.dental", "dental annual limit", "2.2", "£600", "£600")),),
    ),
    Product(
        slug="travel", name="Travel Insurance",
        form_current="TRV-2025-0512", form_superseded="TRV-2023-0298",
        facts=(
            Fact("travel.excess", "standard excess", "3.1", "£50", "£75"),
            Fact("travel.medical", "emergency medical limit", "4.1", "£5,000,000", "£2,000,000"),
            Fact("travel.predep", "pre-departure notification window", "6.2", "48 hours", "72 hours"),
            Fact("travel.cancel", "cancellation notice period", "9.1", "7 days", "14 days"),
        ),
        riders=(("TRV-END-2025-05", "Winter sports cover",
                 Fact("travel.winter", "winter sports cover limit", "2.5", "£1,000", "£1,000")),),
    ),
)

# Internal-only documents (access_tier=internal). Customers must never retrieve these.
INTERNAL_DOCS = (
    ("INT-ADJ-2025", "Adjuster settlement guideline", Fact("int.adj_limit", "adjuster approval limit without referral", "2.1", "£5,000", "£5,000")),
    ("INT-FRD-2025", "Fraud referral rules", Fact("int.fraud", "fraud referral threshold", "4.2", "3 claims in 12 months", "3 claims in 12 months")),
    ("INT-RSV-2025", "Claims reserve policy", Fact("int.reserve", "initial reserve for minor auto claims", "1.3", "£2,500", "£2,500")),
    ("INT-AUT-2025", "Settlement authority matrix", Fact("int.senior_auth", "senior adjuster settlement authority", "3.1", "£25,000", "£25,000")),
)

# General terms: one current document, no superseded version.
GENERAL_FACT = Fact("gen.complaints", "complaints deadline", "12.1", "6 weeks", "6 weeks")

# Topic names used for wiki articles. Topics that match a fact key carry that value.
WIKI_TOPICS = (
    ("file_claim", "How to file a {p} claim", None),
    ("excess_explained", "What the excess means on {p} cover", "excess"),
    ("waiting_explained", "Waiting periods on {p} policies", "waiting"),
    ("notify_deadline", "When to report a {p} claim", "notify"),
    ("cancel_cover", "Cancelling {p} cover", "cancel"),
    ("renew_policy", "Renewing your {p} policy", None),
    ("documents_needed", "Documents needed for a {p} claim", None),
    ("what_excluded", "What is not covered by {p} insurance", None),
    ("update_details", "Updating your {p} policy details", None),
    ("claim_status", "Checking the status of a {p} claim", None),
    ("pay_excess", "Paying your {p} excess", "excess"),
    ("complaints", "Making a complaint about {p} cover", None),
    ("certificate", "Getting a {p} insurance certificate", None),
)
