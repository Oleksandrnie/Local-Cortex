import unittest
from unittest.mock import patch
from urllib.request import Request

from backend.services.http_client import _HttpRedirects, http_urlopen


class HttpClientTests(unittest.TestCase):
    def test_non_http_urls_are_rejected_before_io(self):
        with patch("backend.services.http_client.build_opener") as opener:
            for url in (
                "file:///synthetic.txt",
                "ftp://example.invalid/a",
                "data:text/plain,test",
                "/relative",
            ):
                with self.subTest(url=url), self.assertRaises(ValueError):
                    http_urlopen(url)
            opener.assert_not_called()

    def test_https_request_and_timeout_are_preserved(self):
        req = Request("https://example.invalid/api", data=b"{}", method="POST")
        with patch("backend.services.http_client.build_opener") as build:
            response = http_urlopen(req, timeout=7)
        build.return_value.open.assert_called_once_with(req, timeout=7)
        self.assertIs(response, build.return_value.open.return_value)

    def test_redirect_schemes_and_tls_downgrade_are_rejected(self):
        policy = _HttpRedirects()
        for start, target in [
            ("http://example.invalid", "file:///synthetic"),
            ("http://example.invalid", "ftp://example.invalid/a"),
            ("https://example.invalid", "http://example.invalid"),
        ]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                policy.redirect_request(Request(start), None, 302, "Found", {}, target)
        moved = policy.redirect_request(
            Request("http://example.invalid"), None, 302, "Found", {}, "https://example.invalid/a"
        )
        self.assertEqual(moved.full_url, "https://example.invalid/a")
