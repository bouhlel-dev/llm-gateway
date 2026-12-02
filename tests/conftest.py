from __future__ import annotations

import os

# Settings reads the developer's .env, which in a live checkout points trace export at a local collector.
os.environ["GATEWAY_OTLP_TRACES_ENDPOINT"] = ""
