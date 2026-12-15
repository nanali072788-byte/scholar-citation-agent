import time

import requests


class FetchError(RuntimeError):
    pass


class Client:
    """Serial, bounded retries. Never include the request URL or credentials in errors."""
    def __init__(self):
        self.session = requests.Session()
        self.last = 0

    def get(self, url, params=None, *, pdf=False, headers=None):
        for attempt in range(3):
            time.sleep(max(0, 1 - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            delay = 2 ** attempt
            try:
                with self.session.get(url, params=params, stream=True, headers=headers,
                                      allow_redirects=False, timeout=(10, 30)) as response:
                    if response.status_code == 200:
                        if not pdf:
                            return response.json()
                        buf = bytearray()
                        for chunk in response.iter_content(65536):
                            buf.extend(chunk)
                            if len(buf) > 25 * 1024 * 1024:
                                raise FetchError("pdf_too_large")
                        if not buf.startswith(b"%PDF-"):
                            raise FetchError("invalid_pdf")
                        return bytes(buf)
                    error = f"http_{response.status_code}"
                    if response.status_code not in (429, 500, 502, 503, 504):
                        raise FetchError(error)
                    retry_after = response.headers.get("Retry-After", "")
                    if retry_after:
                        if not retry_after.isdigit() or int(retry_after) > 30:
                            raise FetchError(error)
                        delay = max(delay, int(retry_after))
            except requests.RequestException as exc:
                error = type(exc).__name__
            if attempt < 2:
                time.sleep(delay)
        raise FetchError(error)
