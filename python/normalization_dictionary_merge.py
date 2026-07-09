import pandas as pd
from config import GOLD_ROOT

generated_file = GOLD_ROOT / "normalization_dictionary_generated.csv"
manual_file = GOLD_ROOT / "normalization_dictionary_manual.csv"
output_file = GOLD_ROOT / "normalization_dictionary.csv"

generated = pd.read_csv(generated_file)
manual = pd.read_csv(manual_file)

# Standardize schema
generated = generated.rename(columns={
    "alias": "raw_term"
})

# Add missing columns to generated file
for col in ["canonical_class_id", "rule_type", "confidence"]:
    if col not in generated.columns:
        generated[col] = ""

generated["rule_type"] = generated["rule_type"].replace("", "generated")
generated["confidence"] = generated["confidence"].replace("", "high")

# Keep same column order
columns = [
    "raw_term",
    "canonical_entity_id",
    "canonical_name",
    "canonical_class_id",
    "rule_type",
    "confidence",
    "notes",
]

generated = generated[columns]
manual = manual[columns]

combined = pd.concat(
    [generated, manual],
    ignore_index=True
)

# Normalize raw_term for deduping
combined["raw_term"] = (
    combined["raw_term"]
    .astype(str)
    .str.strip()
)

combined["_dedupe_key"] = combined["raw_term"].str.lower()

# Manual overrides generated because manual comes second
combined = combined.drop_duplicates(
    subset=["_dedupe_key"],
    keep="last"
)

combined = combined.drop(columns=["_dedupe_key"])

combined = combined.sort_values(
    by=["canonical_name", "raw_term"]
)

combined.to_csv(output_file, index=False)

print(f"Generated rows: {len(generated)}")
print(f"Manual rows: {len(manual)}")
print(f"Merged rows: {len(combined)}")
print(f"Wrote: {output_file}")