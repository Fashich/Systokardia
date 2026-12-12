# Deploying the public site

The deploy workflow and the Cloudflare setup steps arrive with P1-39. This page starts with the rule for the data the site is built from.

## One data home for public data

The public bundle publishes the whole hash chain of one ledger, and the chain cannot be published with records left out. `export-static` therefore refuses a ledger that holds any synthetic dataset or known-answer run.

- Keep the public data home for real data only: fetched provider datasets, bars built from them, and the runs on them.
- Run `data synthetic`, known-answer checks and other experiments in a separate data home, chosen with `--home <dir>` or the `SYSTOKARDIA_HOME` environment variable.
- `selftest` and `ledger verify` runs may stay in the public data home; they read no data.

Example, in PowerShell:

```powershell
$env:SYSTOKARDIA_HOME = "D:\systokardia-scratch"
uv run systokardia data synthetic --config synthetic.json
Remove-Item Env:SYSTOKARDIA_HOME
```
