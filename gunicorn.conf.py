"""
gunicorn.conf.py

Production Gunicorn configuration for LoanSense AI.
- preload_app = True verifies SHA-256 and loads the ML pipeline once in the
  master process before forking workers (saves RAM & prevents copy-on-write drift).
- workers = CPU core count (override via GUNICORN_WORKERS if needed).
"""

import multiprocessing
import os

bind = os.environ.get("GUNICORN_BIND", "0.0.0.0:8000")
workers = int(os.environ.get("GUNICORN_WORKERS", str(multiprocessing.cpu_count())))
worker_class = os.environ.get("GUNICORN_WORKER_CLASS", "sync")
preload_app = True

timeout = int(os.environ.get("GUNICORN_TIMEOUT", "60"))
graceful_timeout = 30
keepalive = 5
max_requests = 1000
max_requests_jitter = 100

accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("GUNICORN_LOG_LEVEL", "info")
