# Data Sources

This register lists every external dataset or data provider Systokardia plans to use. A source is added to the codebase only after its license and terms of use are checked and recorded here.

Raw third-party data is never committed to this repository. Local caches live in the gitignored `data/` folder.

| Domain | Source | Intended use | Terms and license | Verified on |
|---|---|---|---|---|
| Markets | Public exchange kline and trade data archives | Bars, ECG metrics, tail risk | To verify | Not yet |
| Markets | Public macro and rate series | Risk-free rate, context variables | To verify | Not yet |
| Cardiac signal | PhysioNet open-access ECG databases | Verify the HRV implementation (FR-E6) | To verify | Not yet |
| Cardiovascular outcomes | Public-use survey data with linked mortality follow-up | Survival analysis (Phase 2) | To verify | Not yet |
| Cardiovascular classification | UCI heart disease datasets | Classification baseline only | To verify | Not yet |
| Insurance portfolio | Synthetic generator in this repository | Claims simulation (Phase 2) | Not applicable | Not applicable |

## Checklist before adding a source

1. Read the provider terms of use, including rules on automated access and redistribution.
2. Record the license, the citation text, and the access date in the table above.
3. Add a provider adapter behind the data interface so the source can be swapped without changing core code.
4. Add the dataset content hash to the ledger on first load.
