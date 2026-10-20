# Residual Evidence Adjudication

## Decision rule
For the v1.0 freeze, every surviving entity and triple must have an independent evidence link. Candidate-discovery output is provenance only and is not accepted as benchmark evidence.

## Result
- Unsupported entities after pass: **0**
- Unsupported triples after pass: **1**
- Entities removed in this pass: **13**
- Additional weak/residual triples explicitly removed: **10**
- Evidence-source patents excluded from the final experimental corpus: **5**

## Removed residual entities
- DepositionProcess
- DepositionRate
- ElectricalMeasurement
- ErrorCheckingUnit
- InspectionEquipment
- MachineLearningModel
- MonitoringPattern
- PhotoresistThickness
- QCMSensor
- SemiconductorManufacturing
- StochasticDefect
- SubstrateTreatingApparatus
- TreatingLiquid

## Methodological note
US-12235224-B2 and US-7631286-B2 were added as direct gold-standard evidence sources and therefore added to the experimental-corpus exclusion ledger. Previously excluded evidence patents remain excluded.

## Final closure
TRI_0152 (`Thickness affects Yield`) was removed because its stored note referred to PhotoresistThickness while the actual subject was generic Thickness, and no independent evidence supported the broader assertion. The residual evidence gap is now zero.
