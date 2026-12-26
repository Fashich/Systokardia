# Deploying the public site

The public site is static (ADR 0009). It is built from two committed folders and deployed to Cloudflare Pages by `.github/workflows/pages-deploy.yml`:

- `web/`: the web app (Vite, Preact, TypeScript, Tailwind; ADR 0008). Its build in `web/dist/` holds the pages, the self-hosted fonts and `_headers` with the security headers (from `web/public/_headers`). It reads everything it shows from the bundle and verifies the ledger in the browser.
- `site/bundle/`: the public bundle from `systokardia export-static` (layout in `docs/PUBLIC_BUNDLE.md`). CI has no ledger, so the bundle is exported on the owner's machine and committed.

The workflow verifies the bundle (`systokardia verify-static site/bundle`), checks and builds the web app (`npm ci`, then `npm run check`: lint, type check, tests, build), assembles `web/dist` plus the bundle under `bundle/` into `dist/` (`scripts/build_site.py`), uploads `dist/` as an artifact, and deploys it with `wrangler pages deploy`. It runs on tags starting with `v` and by hand, never on pull requests. Its token permissions are `contents: read`.

## One data home for public data

The public bundle publishes the whole hash chain of one ledger, and the chain cannot be published with records left out. `export-static` therefore refuses a ledger that holds any synthetic dataset or known-answer run.

- Keep the public data home for real data only: fetched provider datasets, bars built from them, and the runs on them.
- Run `data synthetic`, known-answer checks and other experiments in a separate data home, chosen with `--home <dir>` or the `SYSTOKARDIA_HOME` environment variable.
- `selftest` runs may stay in the public data home. They read no dataset, are not counted as trials, and the export publishes them like any other record. `ledger verify` appends a `verify` run, which may stay too.
- `selftest` records its outcome in the ledger by default. A record can never be removed, and it appears in the next exported bundle. Keep the default when you want a lasting record that hashing and seeded randomness gave the pinned answers on this machine and code version, for example after an upgrade. Use `selftest --no-record` for a quick check, in scripts, or when trying out the installation: it runs the same checks and writes nothing.

Example, in PowerShell:

```powershell
$env:SYSTOKARDIA_HOME = "D:\systokardia-scratch"
uv run systokardia data synthetic --config synthetic.json
Remove-Item Env:SYSTOKARDIA_HOME
```

## Updating the bundle

The export never overwrites files, so remove the old bundle first. In PowerShell, from the repository root:

```powershell
Remove-Item -Recurse -Force site\bundle
uv run systokardia export-static --out site\bundle
uv run systokardia verify-static site\bundle
```

Review the diff of `site/bundle` and ship it like any other change. Two exports of the same ledger are byte-identical, so an unchanged ledger gives no diff. `.gitattributes` keeps the bundle bytes unconverted, because every file is hashed.

## One-time setup (done by the owner)

No token value is ever pasted into chat, files, commits or logs.

1. **Create the Pages project.** In the Cloudflare dashboard, open Workers & Pages, create a Pages project with Direct Upload, and give it a name of lowercase letters, digits and hyphens, for example `systokardia`. Keep the production branch `main`; the workflow deploys with `--branch=main`, so each deploy goes to production. If the dashboard asks for files to create the project, build them locally (see Previewing the site) and upload `dist/`.
2. **Create an API token.** In My Profile, API Tokens, create a custom token with the permission Account, Cloudflare Pages, Edit, and limit Account Resources to your one account. This permission covers every Pages project in the account; the Cloudflare documentation read on 2026-12-19 shows no way to limit it to one project. If the account holds other Pages projects, the token can change them too. Set an expiry date if you want the token to lapse. Copy the token once; Cloudflare shows it only at creation.
3. **Copy the account id.** The dashboard shows the Account ID on the account overview and in the API section of a zone overview.
4. **Add the settings to GitHub.** In the repository, Settings, Secrets and variables, Actions:
   - secret `CLOUDFLARE_API_TOKEN`: the token from step 2;
   - secret `CLOUDFLARE_ACCOUNT_ID`: the id from step 3;
   - variable `CLOUDFLARE_PAGES_PROJECT`: the project name from step 1.

Until all three exist, the deploy job ends with a notice that the deploy was skipped, and the build job still runs.

## Previewing the site

In PowerShell, from the repository root:

```powershell
npm --prefix web ci
npm --prefix web run build
Remove-Item -Recurse -Force dist -ErrorAction SilentlyContinue
uv run python scripts/build_site.py
npm --prefix web run preview
```

The preview serves `dist/` at http://localhost:4173 without the headers from `_headers`; Cloudflare applies those.

## Running it

GitHub lists a workflow for Run workflow only once the workflow file is on the default branch (`main`). Until the first release merges `develop` into `main`, pages-deploy does not appear in the Actions list.

- **Dry run.** Actions, pages-deploy, Run workflow, with `dry_run` ticked (the default). The build job verifies the bundle and uploads the site as the artifact `site`; nothing is deployed. Download it to check what would go live.
- **Deploy by hand.** Run workflow with `dry_run` unticked.
- **Release.** Pushing a tag starting with `v` builds and deploys.

The free plan allows 20,000 files and 25 MiB per file; `export-static` and `scripts/build_site.py` stop with a message before either is exceeded.
