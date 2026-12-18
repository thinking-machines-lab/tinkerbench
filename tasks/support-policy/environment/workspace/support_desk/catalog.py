"""The desk's catalog: card products and their card types, customer tiers, home regions. (The database is built from
it; the desk's policy numbers are not here.)"""

PRODUCTS = {
 "Everyday Card": "credit",
 "Everyday Cash Back": "credit",
 "Everyday Flex": "credit",
 "Meadow Rewards": "credit",
 "Summit Rewards": "credit",
 "Orchard Dining Rewards": "credit",
 "Voyager": "credit",
 "Voyager Elite": "credit",
 "Compass Air Miles": "credit",
 "Harbor Business": "credit",
 "Foundry Business Plus": "credit",
 "Checking Debit": "debit",
 "Student Debit": "debit",
 "Kestrel Debit Premier": "debit",
 "Secured Builder": "debit",
 "Prepaid Go": "debit"
}
TIERS = ["standard", "plus", "reserve"]
REGIONS = ["Coastal", "Highland", "Lakes", "Plains", "Delta"]
