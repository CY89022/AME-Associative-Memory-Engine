import time

import httpx


class MemoryClient:
    def __init__(self, base_url, api_key, transport=None):
        self.http = httpx.Client(
            base_url=base_url, headers={"X-API-Key": api_key}, timeout=90, transport=transport
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.http.close()

    def request(self, method, path, **kwargs):
        r = self.http.request(method, path, **kwargs)
        r.raise_for_status()
        return r.json()

    def submit(self, **message):
        return self.request("POST", "/v1/messages", json=message)

    def recall(self, query, **options):
        return self.request("POST", "/v1/recall", json={"query": query, **options})

    def wait(self, job_id, timeout=120):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.request("GET", f"/v1/jobs/{job_id}")
            if job["status"] in {"SUCCEEDED", "FAILED", "CANCELLED"}:
                return job
            time.sleep(0.2)
        raise TimeoutError("job wait timed out")
