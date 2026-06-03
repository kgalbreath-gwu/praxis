import pandas as pd

from config import GOLD_ROOT

generated_file = GOLD_ROOT / "normalization_dictionary_generated.csv"
manual_file = GOLD_ROOT / "normalization_dictionary_manual.csv"
output_file = GOLD_ROOT / "normalization_dictionary.csv"

generated = pd.read_csv(generated_file)
manual = pd.read_csv(manual_file)

combined = pd.concat(
    [generated, manual],
    ignore_index=True
)

combined = combined.drop_duplicates(
    subset=["alias"],
    keep="last"   # manual overrides generated
)

combined = combined.sort_values(
    by=["canonical_name", "alias"]
)

combined.to_csv(
    output_file,
    index=False
)

print(f"Wrote {len(combined)} rows to {output_file}")