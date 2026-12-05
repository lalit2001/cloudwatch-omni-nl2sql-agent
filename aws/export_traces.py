"""Download agent spans from CloudWatch Logs and save one JSON file per trace.
Usage: .venv/bin/python aws/export_traces.py [--hours 24] [--trace <trace_id>]
Output: traces/<trace_id>.json  + a printed summary tree per trace."""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import boto3

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app.config  # noqa: F401  loads .env and drops blank AWS_* vars

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "traces"
GROUP = os.environ["TRACE_LOG_GROUP"]

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=24)
ap.add_argument("--trace")
a = ap.parse_args()

logs = boto3.client("logs", region_name=os.environ.get("AWS_REGION", "us-east-1"))
kw = {"logGroupName": GROUP, "startTime": int((time.time() - a.hours * 3600) * 1000)}
if a.trace:
    kw["filterPattern"] = f'"{a.trace}"'
traces = defaultdict(list)
for page in logs.get_paginator("filter_log_events").paginate(**kw):
    for e in page["events"]:
        try:
            s = json.loads(e["message"])
        except json.JSONDecodeError:
            continue
        traces[s.get("traceId")].append(s)

OUT.mkdir(exist_ok=True)
agent = os.environ.get("AGENT_NAME")
traces = {t: sp for t, sp in traces.items() if any(x.get("name") == agent for x in sp)}
for tid, spans in sorted(traces.items(), key=lambda kv: min(s.get("startTimeUnixNano", 0) for s in kv[1])):
    spans.sort(key=lambda s: s.get("startTimeUnixNano", 0))
    (OUT / f"{tid}.json").write_text(json.dumps(spans, indent=2))
    root = next((s for s in spans if s.get("name") == os.environ.get("AGENT_NAME")), spans[0])
    attrs = root.get("attributes", {})
    dur = (root.get("endTimeUnixNano", 0) - root.get("startTimeUnixNano", 0)) / 1e6
    print(f"\n{tid}  {dur:.0f} ms  session={attrs.get('session.id')}")
    print(f"  Q: {str(attrs.get('input.value', ''))[:100]}")
    for s in spans:
        kind = s.get("attributes", {}).get("openinference.span.kind", "")
        if kind:
            d = (s.get("endTimeUnixNano", 0) - s.get("startTimeUnixNano", 0)) / 1e6
            print(f"    {kind:6} {s.get('name'):28} {d:7.0f} ms  {s.get('status', {}).get('code', '')}")
print(f"\nSaved {len(traces)} agent traces to {OUT}/")
