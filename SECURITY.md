# Security

## Report a vulnerability

Use **Security → Report a vulnerability** in the PaperFlow repository. If private reporting is unavailable, contact a maintainer privately to arrange a disclosure channel. Keep the report private while the maintainers investigate and coordinate disclosure.

Include the affected version or commit, whether the issue affects local or public mode, the reproduction steps and the observed impact. Use a disposable library when possible and redact tokens, provider keys and personal paper data. Report issues in the latest release or on `main` when you can reproduce them there.

## Security boundaries

- **Local workbench.** The launcher binds to `127.0.0.1`. The API checks local Host and Origin values and requires the per-instance `X-PF-Token` on mutating requests. Keep the local service on loopback.
- **Community sources.** The server validates outbound URLs and redirect destinations to protect against server-side request forgery (SSRF). Community reads require public addresses by default. A self-hosted deployment can explicitly opt into trusted private sources.
- **Shared editions.** Community bundles use script-free HTML and SVG, with checks for allowed fields and asset paths. Shared diagrams run in a sandbox with scripting disabled. Public notes and reading progress stay in the browser unless exported by the reader.
- **Community identity.** GitHub Device Flow requests only `read:user`. The gateway's GitHub App has access to the library repository and creates the submission PR. A custom gateway needs explicit approval before the local app shares the GitHub credential with it.
- **Release artifacts.** The installer checks the Git-tracked SHA-256 before extracting a release archive. For releases without a pin, GitHub CLI can verify provenance tied to the repository, release workflow, tag and commit.
