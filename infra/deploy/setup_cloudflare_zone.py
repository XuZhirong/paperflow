#!/usr/bin/env python3
"""Reconcile the PaperFlow CDN in the shared NowLab Cloudflare zone."""

import argparse
import json
import os
import re
from typing import Any

import httpx

API = "https://api.cloudflare.com/client/v4"
ZONE_DOMAIN = "nowlab.app"
CDN_HOST = "paperflow-cdn.nowlab.app"
CDN_LABELS = {"paperflow-cdn", "paperflow-dev"}
RESERVED_LABELS = {"www", "api", "cdn", "auth", "docs", "status"}
RULE_PREFIX = "paperflow_"
CACHE_REF = "paperflow_cache_json"
CACHE_PHASE = "http_request_cache_settings"
TRANSFORM_PHASES = ("http_request_transform", "http_request_late_transform", "http_response_headers_transform")


def desired_state(zone_domain: str, cdn_host: str, *, zone_id: str, account_id: str) -> dict[str, Any]:
    zone_domain = zone_domain.lower().removesuffix(".")
    cdn_host = cdn_host.lower().removesuffix(".")
    if zone_domain != ZONE_DOMAIN:
        raise ValueError(f"the zone domain must be {ZONE_DOMAIN}")
    label, _, parent = cdn_host.partition(".")
    if cdn_host == zone_domain or (parent == zone_domain and label in RESERVED_LABELS):
        raise ValueError(f"reserved hostname: {cdn_host}")
    if parent != zone_domain or label not in CDN_LABELS:
        raise ValueError(f"the CDN host must be {CDN_HOST} or the optional paperflow-dev.{ZONE_DOMAIN}")
    for name, value in (("zone", zone_id), ("account", account_id)):
        if not re.fullmatch(r"[0-9a-fA-F]{32}", value):
            raise ValueError(f"the Cloudflare {name} ID must be 32 hexadecimal characters")
    return {
        "zone_domain": zone_domain,
        "zone_id": zone_id.lower(),
        "account_id": account_id.lower(),
        "ssl": {"required": "strict", "read_only": True},
        "rulesets": {
            **{phase: [] for phase in TRANSFORM_PHASES},
            CACHE_PHASE: [
                {
                    "ref": CACHE_REF,
                    "description": f"[paperflow] Cache JSON on {label}",
                    "enabled": True,
                    "expression": f'(http.host eq "{cdn_host}" and http.request.uri.path.extension eq "json")',
                    "action": "set_cache_settings",
                    "action_parameters": {
                        "cache": True,
                        "edge_ttl": {"mode": "respect_origin"},
                        "browser_ttl": {"mode": "respect_origin"},
                    },
                },
            ],
        },
        "cleanup": {"obsolete_rule_ref_prefix": RULE_PREFIX, "retain": [CACHE_REF]},
    }


class ZoneAPI:
    def __init__(self, client: httpx.Client, zone_id: str):
        self.client = client
        self.path = f"/zones/{zone_id}"

    def call(self, method: str, path: str, *, not_found: bool = False, **kwargs):
        response = self.client.request(method, self.path + path, **kwargs)
        if not_found and response.status_code == 404:
            return None
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(f"Cloudflare {method} {path}: HTTP {response.status_code}") from exc
        if not response.is_success or payload.get("success") is not True:
            errors = ", ".join(f"{error.get('code', '?')} {error.get('message', '')}"
                               for error in payload.get("errors", []))
            raise RuntimeError(f"Cloudflare {method} {path}: HTTP {response.status_code} {errors}".strip())
        return payload["result"]


def reconcile(api: ZoneAPI, state: dict[str, Any]) -> list[str]:
    zone = api.call("GET", "")
    if (zone.get("id") != state["zone_id"] or zone.get("name") != ZONE_DOMAIN
            or (zone.get("account") or {}).get("id") != state["account_id"]):
        raise RuntimeError("Cloudflare zone or account does not match NowLab")
    if api.call("GET", "/settings/ssl")["value"] != "strict":
        raise RuntimeError("NowLab SSL must already be Full (strict). Ask the zone owner to verify it.")

    entries = {
        phase: api.call("GET", f"/rulesets/phases/{phase}/entrypoint", not_found=True)
        for phase in state["rulesets"]
    }
    changes = []
    for phase in (CACHE_PHASE, *TRANSFORM_PHASES):
        desired = state["rulesets"][phase]
        entry = entries[phase]
        if entry is None:
            if desired:
                api.call("POST", "/rulesets", json={
                    "name": "Zone Cache Rules", "kind": "zone", "phase": phase, "rules": desired,
                })
                changes.append(f"Created {CACHE_REF}")
            continue

        endpoint = f"/rulesets/{entry['id']}/rules"
        retained = None
        for rule in entry.get("rules", []):
            ref = rule.get("ref")
            if not isinstance(ref, str) or not ref.startswith(RULE_PREFIX):
                continue
            if desired and ref == CACHE_REF and retained is None:
                retained = rule
            else:
                api.call("DELETE", f"{endpoint}/{rule['id']}")
                changes.append(f"Removed {ref} from {phase}")

        if desired:
            rule = desired[0]
            if retained is None:
                api.call("POST", endpoint, json=rule)
                changes.append(f"Created {CACHE_REF}")
            elif any(retained.get(key) != value for key, value in rule.items()):
                api.call("PATCH", f"{endpoint}/{retained['id']}", json=rule)
                changes.append(f"Updated {CACHE_REF}")

    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zone-domain", default=ZONE_DOMAIN)
    parser.add_argument("--cdn-host", default=CDN_HOST)
    parser.add_argument("--zone-id", default=os.environ.get("CLOUDFLARE_ZONE_ID"), help="Defaults to CLOUDFLARE_ZONE_ID")
    parser.add_argument("--account-id", default=os.environ.get("CLOUDFLARE_ACCOUNT_ID"), help="Defaults to CLOUDFLARE_ACCOUNT_ID")
    parser.add_argument("--dry-run", action="store_true", help="Print the desired configuration without network calls")
    args = parser.parse_args()
    if not args.zone_id:
        parser.error("set CLOUDFLARE_ZONE_ID or pass --zone-id")
    if not args.account_id:
        parser.error("set CLOUDFLARE_ACCOUNT_ID or pass --account-id")
    try:
        state = desired_state(args.zone_domain, args.cdn_host, zone_id=args.zone_id, account_id=args.account_id)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return

    token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not token:
        parser.error("set CLOUDFLARE_API_TOKEN")
    try:
        with httpx.Client(base_url=API, headers={"Authorization": f"Bearer {token}"}, timeout=20) as client:
            changes = reconcile(ZoneAPI(client, state["zone_id"]), state)
    except (httpx.HTTPError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Cloudflare setup failed: {exc}\n")
    print("\n".join(changes) if changes else "NowLab PaperFlow CDN configuration is up to date")


if __name__ == "__main__":
    main()
