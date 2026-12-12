"""HTTP(S)-only urllib transport using standard system TLS verification."""

from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


def _require_http_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("http_url_required")


class _HttpRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _require_http_url(newurl)
        if urlsplit(req.full_url).scheme == "https" and urlsplit(newurl).scheme != "https":
            raise ValueError("https_redirect_downgrade")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def http_urlopen(url, *args, **kwargs):
    _require_http_url(url.full_url if isinstance(url, Request) else url)
    # Default HTTPSHandler retains system certificate and hostname verification.
    return build_opener(_HttpRedirects()).open(url, *args, **kwargs)
