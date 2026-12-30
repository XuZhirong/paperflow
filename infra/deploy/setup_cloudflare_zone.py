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
ZONE_ID = "dd3247ed1e4f935422dee05b0a3683a8"
ACCOUNT_ID = "46d21b8e596fa5c1b662926e734a5491"
CDN_HOST = "paperflow-cdn.nowlab.app"
CDN_LABELS = {"paperflow-cdn", "paperflow-dev"}
RESERVED_LABELS = {"www", "api", "cdn", "auth", "docs", "status"}
DNS_COMMENT = "app:paperflow"
B2_HOST = re.compile(r"f[0-9]+\.backblazeb2\.com")
RULE_PREFIX = "paperflow_"
CACHE_REF = "paperflow_cache_json"
CACHE_PHASE = "http_request_cache_settings"
TRANSFORM_PHASES = ("http_request_transform", "http_request_late_transform", "http_response_headers_transform")


def desired_state(zone_domain: str, cdn_host: str, b2_host: str) -> dict[str, Any]:
    zone_domain, cdn_host, b2_host = (value.lower().removesuffix(".")
                                      for value in (zone_domain, cdn_host, b2_host))
    if zone_domain != ZONE_DOMAIN:
        raise ValueError(f"the zone domain must be {ZONE_DOMAIN}")
    label, _, parent = cdn_host.partition(".")
    if cdn_host == zone_domain or (parent == zone_domain and label in RESERVED_LABELS):
        raise ValueError(f"reserved hostname: {cdn_host}")
    if parent != zone_domain or label not in CDN_LABELS:
        raise ValueError(f"the CDN host must be {CDN_HOST} or the optional paperflow-dev.{ZONE_DOMAIN}")
    if not B2_HOST.fullmatch(b2_host):
        raise ValueError("invalid B2 friendly endpoint host")

    return {
        "zone_domain": zone_domain,
        "zone_id": ZONE_ID,
        "account_id": ACCOUNT_ID,
        "ssl": {"required": "strict", "read_only": True},
        "dns": {
            "type": "CNAME", "name": cdn_host, "content": b2_host,
            "proxied": True, "ttl": 1, "comment": DNS_COMMENT,
        },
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
    def __init__(self, client: httpx.Client):
        self.client = client
        self.path = f"/zones/{ZONE_ID}"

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
    if (zone.get("id") != ZONE_ID or zone.get("name") != ZONE_DOMAIN
            or (zone.get("account") or {}).get("id") != ACCOUNT_ID):
        raise RuntimeError("Cloudflare zone or account does not match NowLab")
    if api.call("GET", "/settings/ssl")["value"] != "strict":
        raise RuntimeError("NowLab SSL must already be Full (strict). Ask the zone owner to verify it.")

    dns = state["dns"]
    records = api.call("GET", "/dns_records", params={"name": dns["name"]})
    conflicts = [record for record in records if record["name"] == dns["name"]
                 and record["type"] in {"A", "AAAA", "CNAME"}]
    if conflicts and (len(conflicts) != 1 or conflicts[0]["type"] != "CNAME"):
        raise RuntimeError(f"Conflicting DNS records on {dns['name']}")
    current = conflicts[0] if conflicts else None
    if current is not None and current.get("comment") != DNS_COMMENT:
        if current.get("comment") or current.get("content") != dns["content"]:
            raise RuntimeError(f"CNAME {dns['name']} is not owned by app:paperflow")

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

    if current is None:
        api.call("POST", "/dns_records", json=dns)
        changes.append(f"Created proxied CNAME {dns['name']}")
    elif any(current.get(key) != value for key, value in dns.items()):
        api.call("PATCH", f"/dns_records/{current['id']}", json=dns)
        changes.append(f"Updated proxied CNAME {dns['name']}")
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zone-domain", default=ZONE_DOMAIN)
    parser.add_argument("--cdn-host", default=CDN_HOST)
    parser.add_argument("--b2-friendly-host", required=True, help="B2 download host, for example f004.backblazeb2.com")
    parser.add_argument("--dry-run", action="store_true", help="Print the desired configuration without network calls")
    args = parser.parse_args()
    try:
        state = desired_state(args.zone_domain, args.cdn_host, args.b2_friendly_host)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return

    token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not token:
        parser.error("set CLOUDFLARE_API_TOKEN")
    if os.environ.get("CLOUDFLARE_ZONE_ID", ZONE_ID) != ZONE_ID:
        parser.error("CLOUDFLARE_ZONE_ID must match the locked NowLab zone")
    if os.environ.get("CLOUDFLARE_ACCOUNT_ID", ACCOUNT_ID) != ACCOUNT_ID:
        parser.error("CLOUDFLARE_ACCOUNT_ID must match the locked NowLab account")
    try:
        with httpx.Client(base_url=API, headers={"Authorization": f"Bearer {token}"}, timeout=20) as client:
            changes = reconcile(ZoneAPI(client), state)
    except (httpx.HTTPError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Cloudflare setup failed: {exc}\n")
    print("\n".join(changes) if changes else "NowLab PaperFlow CDN configuration is up to date")


if __name__ == "__main__":
    main()
