"""
locustfile.py

Locust load test for LoanSense AI.
Run against a staging/dev instance (e.g. with RATE_LIMIT_ENABLED=0 for capacity testing,
or default limits to observe 429 enforcement):

    locust -f locustfile.py --host=http://127.0.0.1:5000
"""

from __future__ import annotations

import re
from locust import HttpUser, between, task

_CSRF_META_RE = re.compile(r'<meta name="csrf-token" content="([^"]+)">')

_SAMPLE_PAYLOAD = {
    "Loan_Type": "Home Loan",
    "Gender": "Female",
    "Married": "Yes",
    "Dependents": "0",
    "Education": "Graduate",
    "Self_Employed": "No",
    "ApplicantIncome": "6500",
    "CoapplicantIncome": "2500",
    "LoanAmount": "120000",
    "Loan_Amount_Term": "360",
    "Credit_History": "1",
    "Property_Area": "Urban",
    "Has_Existing_Loans": "No",
    "Num_Existing_Loans": "0",
    "Existing_Monthly_EMI": "0",
}


class LoanSenseUser(HttpUser):
    wait_time = between(1.0, 3.0)

    def on_start(self) -> None:
        self.csrf_token: str = ""
        self._refresh_csrf_token()

    def _refresh_csrf_token(self) -> None:
        with self.client.get("/", name="GET /", catch_response=True) as resp:
            if resp.status_code == 200:
                match = _CSRF_META_RE.search(resp.text)
                if match:
                    self.csrf_token = match.group(1)
                    resp.success()
                else:
                    resp.failure("Missing CSRF meta token")
            else:
                resp.failure(f"Unexpected status {resp.status_code}")

    @task(2)
    def check_healthz(self) -> None:
        self.client.get("/healthz", name="GET /healthz")

    @task(3)
    def view_home(self) -> None:
        self._refresh_csrf_token()

    @task(2)
    def submit_prediction(self) -> None:
        if not self.csrf_token:
            self._refresh_csrf_token()
        payload = dict(_SAMPLE_PAYLOAD)
        payload["csrf_token"] = self.csrf_token
        with self.client.post("/predict", data=payload, name="POST /predict", catch_response=True) as resp:
            if resp.status_code in (200, 429):
                resp.success()
            else:
                resp.failure(f"Unexpected /predict status {resp.status_code}")

    @task(2)
    def simulate_what_if(self) -> None:
        if not self.csrf_token:
            self._refresh_csrf_token()
        headers = {"X-CSRFToken": self.csrf_token}
        with self.client.post(
            "/api/simulate",
            json=_SAMPLE_PAYLOAD,
            headers=headers,
            name="POST /api/simulate",
            catch_response=True,
        ) as resp:
            if resp.status_code in (200, 429):
                resp.success()
            else:
                resp.failure(f"Unexpected /api/simulate status {resp.status_code}")
