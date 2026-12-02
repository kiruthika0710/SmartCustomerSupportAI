import requests

class APIError(Exception):
    pass

class APIClient:
    def __init__(self, base_url: str, api_key: str, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({
            "X-API-Key": api_key,
            "Accept": "application/json",
            "Content-Type": "application/json",
        })
        self.timeout = timeout

    def _request(self, method, path, **kwargs):
        try:
            response = self.session.request(
                method, f"{self.base_url}{path}",
                timeout=self.timeout, **kwargs
            )
        except requests.exceptions.ConnectionError as exc:
            raise APIError("Cannot connect to the backend. Check that Docker is running and API is available at the configured URL.") from exc
        except requests.exceptions.Timeout as exc:
            raise APIError("The backend request timed out. Please try again.") from exc

        if not response.ok:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            if response.status_code == 401:
                raise APIError("Authentication failed. Check the API key in the sidebar.")
            if response.status_code == 403:
                raise APIError(f"Your API role does not have permission for this operation. Details: {detail}")
            raise APIError(f"Backend returned HTTP {response.status_code}: {detail}")

        if response.status_code == 204 or not response.content:
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise APIError("Backend returned a response that was not valid JSON.") from exc

    def get(self, path, params=None):
        return self._request("GET", path, params=params)

    def post(self, path, payload=None):
        return self._request("POST", path, json=payload or {})

    def delete(self, path):
        return self._request("DELETE", path)

    def ready(self):
        return self.get("/health/ready")

    def info(self):
        return self.get("/api/v1/info")

    def analyze(self, payload):
        return self.post("/api/v1/predict/all", payload)

    def history(self, page=1, page_size=20, ticket_id=None, priority=None):
        params = {"page": page, "page_size": page_size}
        if ticket_id:
            params["ticket_id"] = ticket_id
        if priority:
            params["priority"] = priority
        return self.get("/api/v1/history", params=params)

    def statistics(self):
        return self.get("/api/v1/history/statistics/summary")

    def monitoring(self):
        return self.get("/api/v1/monitoring/metrics")
