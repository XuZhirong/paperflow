# Install PaperFlow with a coding agent

The supported local install targets are macOS and Linux. Complete the steps in order. The expected result is an HTTP 200 from `/api/health` with `"status": "ok"` and `"db_ready": true`.

| Input | Default |
| --- | --- |
| `REPO_URL` | `https://github.com/chiron-xu/paperflow.git` |
| `RELEASE_TAG` | The `tag_name` of that repository's latest published stable release |
| `PORT` | `8765` |
| `PAPERFLOW_DATA_DIR` | `data/` at the checkout root |

## Checklist

1. **Select the checkout.** Resolve `RELEASE_TAG` from the repository's Releases page or the GitHub REST endpoint `GET /repos/chiron-xu/paperflow/releases/latest`. Set `REPO_URL` and `RELEASE_TAG` in the shell before cloning. Use an existing checkout as-is when the user wants to keep working there. For a new checkout with the release bundle:

   ```bash
   git clone --branch "$RELEASE_TAG" "$REPO_URL" paperflow
   cd paperflow
   ```

   For a development checkout or a repository that has yet to publish a release, use `git clone --branch main "$REPO_URL" paperflow` and install Node.js 24 with npm.
2. **Find or install uv.** Run `uv --version`. If it is missing, install it with the user's package manager or Astral's [official installer](https://docs.astral.sh/uv/getting-started/installation/). Add the executable to `PATH`. uv selects Python 3.12 and installs it if needed.
3. **Prepare the install.** From the checkout root, run `./start.sh --check-only` and require exit code 0. A release with a pinned frontend checksum uses the verified bundle without Node.js or GitHub CLI. A download or verification failure falls back to a source build with npm.
4. **Start the server.** Run `./start.sh` in a persistent terminal or a managed background session. Use `./start.sh --open` if the user wants the browser opened on this machine. Use `./start.sh --port 8800` to choose an available alternate port.
5. **Verify readiness.** Run the request below, using the selected port, and check that the JSON has `status: "ok"` and `db_ready: true`. If startup is still in progress, retry for up to 30 seconds. Report the working URL to the user and leave the service running.

   ```bash
   curl --fail --silent --show-error http://127.0.0.1:8765/api/health
   ```

A model is optional for local startup. The user can enter their OpenAI-compatible provider URL and credentials in Settings to generate translations and AI insights. Keep credentials out of shell transcripts and issue reports.

## macOS LaunchAgent

If the user wants PaperFlow to run at login, complete the checklist through preparation, stop any foreground PaperFlow process on the chosen port, then run:

```bash
bash scripts/install_launchagent.sh --dry-run
bash scripts/install_launchagent.sh
bash scripts/status.sh --strict
```

The installer replaces the existing PaperFlow LaunchAgent. Pass `--port PORT` to the installer if using a custom port. To stop the service and remove the LaunchAgent, run `bash scripts/uninstall_launchagent.sh`. The local library is preserved.

## Troubleshooting

| Observed result | Action |
| --- | --- |
| `uv` missing | Install uv, confirm `uv --version`, and retry preparation. |
| Python imports fail or the virtual environment is stale | Run `./start.sh --sync --check-only` to restore the locked environment. |
| BabelDOC installation fails | Check package registry access and retry `./start.sh --check-only`. The launcher installs BabelDOC 0.8.2 in `.babeldoc/`. |
| `no exact release tag` and npm is missing | Clone a published release tag or install Node.js 24 and npm for the current checkout. |
| Release download fails or reports a SHA-256 mismatch | Check repository identity, tag, and network access. Retry against the published release, or use Node.js 24 with `./start.sh --rebuild --check-only` to build from source. |
| Address already in use | Choose a free port with `./start.sh --port 8800` and probe that port. |
| Health returns a non-200 or `db_ready` is false | Read the launcher output, fix the startup error, and repeat the health request. For a LaunchAgent, use `bash scripts/status.sh` for the logs. |
| Health is ready but no browser opened | Open the reported loopback URL directly. Headless sessions can complete installation with the health request. |
