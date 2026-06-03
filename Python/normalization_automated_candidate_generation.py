import pandas as pd
import inflect
from config import ENTITIES_FILE
from config import GOLD_ROOT

p = inflect.engine()

OUTPUT_FILE = GOLD_ROOT / "normalization_dictionary_generated.csv"

entities = pd.read_csv(
    ENTITIES_FILE
)

rows = []

for _, row in entities.iterrows():

    canonical = row["preferred_name"]
    entity_id = row["entity_id"]

    rows.append({
        "alias": canonical.lower(),
        "canonical_name": canonical,
        "canonical_entity_id": entity_id,
        "notes": "case normalization"
    })

    plural = p.plural(canonical)

    if plural.lower() != canonical.lower():
        rows.append({
            "alias": plural.lower(),
            "canonical_name": canonical,
            "canonical_entity_id": entity_id,
            "notes": "plural normalization"
        })

df = pd.DataFrame(rows)

df = df.drop_duplicates(
    subset=["alias"]
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"Generated {len(df)} normalization entries")