import os

DEFAULT_BASE_URL = "http://localhost:8888"
DEFAULT_TOKENS = 8_192
DEFAULT_TOKEN_RATIO = 0.8
LOG_GLOB = os.path.expanduser("~/.unsloth/studio/logs/llama-server/*.log")

NEEDLE_POSITIONS = {
    "ALPHA (start, 2%)": 0.02,
    "BETA (mid-1, 35%)": 0.35,
    "GAMMA (mid-2, 65%)": 0.65,
    "DELTA (end, 95%)": 0.95,
}

FILLER_WORDS = [
    "system",
    "process",
    "data",
    "network",
    "protocol",
    "latency",
    "throughput",
    "memory",
    "allocation",
    "buffer",
    "cache",
    "register",
    "thread",
    "kernel",
    "module",
    "interface",
    "packet",
    "routing",
    "storage",
    "cluster",
    "node",
]
