"""Local fake websites for offline end-to-end tests.

* acme   - JS-rendered homepage, inline CSS/SVG/scripts, footer emails, an /about
           page that links to /leadership (only reachable via the agent loop),
           /team 404s, /contact is a Cloudflare-style bot wall (403).
* slow   - homepage OK, every subpage hangs longer than the page timeout.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NAV = """<header><nav><a href="/">Home</a><a href="/about">About us</a><a href="/pricing">Pricing</a>
<a href="/contact">Contact</a><a href="/login">Log in</a><a href="/blog/2024/launch-week">Blog</a>
<a href="https://twitter.com/acme">Twitter</a></nav></header>"""
FOOTER = """<footer><p>Questions? <a href="mailto:hello@acme.dev">hello@acme.dev</a> or
support@acme.dev</p><a href="/careers">Careers</a><a href="/privacy">Privacy</a></footer>"""
STYLE = "<style>" + ".x{color:red}" * 400 + "</style>"
SVG = "<svg width='10' height='10'>" + "<path d='M0 0L10 10'/>" * 200 + "</svg>"


def page(body: str, host: str, title: str) -> str:
    return (f"<html><head><title>{title}</title><meta name='description' content='Acme makes rockets "
            f"for developers. Launch in minutes.'>{STYLE}</head><body>{NAV}{SVG}<main>{body}</main>"
            f"{FOOTER}<script>var big='{'a' * 5000}';</script></body></html>")


ACME = {
    "/": lambda h: page(
        """<div id="app">Loading...</div>
        <script>
          setTimeout(() => { document.getElementById('app').innerHTML =
            '<h1>Acme: rocket APIs for developers</h1><p>Acme gives backend developers a single API to ' +
            'launch, track and land rockets. Teams at startups and enterprises ship faster with Acme.</p>' +
            '<p>Trusted by 10,000 engineering teams.</p>'; }, 300);
        </script>""", h, "Acme | Rocket APIs"),
    "/about": lambda h: page(
        """<h1>About Acme</h1><p>Founded in 2019, Acme is on a mission to make space accessible to every
        developer.</p><p>Meet the people behind it on our <a href="/leadership">leadership page</a>.</p>""",
        h, "About - Acme"),
    "/pricing": lambda h: page("<h1>Pricing</h1><p>Free tier, Pro at $25/month, Enterprise custom.</p>",
                               h, "Pricing - Acme"),
    "/leadership": lambda h: page(
        """<h1>Leadership</h1>
        <div class="card"><h3>Jane Rivera</h3><p>Co-founder &amp; CEO</p>
          <a href="https://www.linkedin.com/in/jane-rivera-acme?trk=x">LinkedIn</a></div>
        <div class="card"><h3>Omar Haddad</h3><p>Co-founder &amp; CTO</p>
          <a href="https://linkedin.com/in/omarhaddad/">LinkedIn</a></div>
        <div class="card"><h3>Li Wei</h3><p>VP Engineering</p></div>""", h, "Leadership - Acme"),
}
CHALLENGE = ("<html><head><title>Just a moment...</title></head><body>"
             "<div id='cf-challenge'>Checking your browser</div></body></html>")
SITEMAP = """<?xml version="1.0"?><urlset><url><loc>http://{h}/about</loc></url>
<url><loc>http://{h}/pricing</loc></url><url><loc>http://{h}/careers</loc></url></urlset>"""


def make_handler(kind: str):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep test output clean
            pass

        def _send(self, code: int, body: str, ctype: str = "text/html; charset=utf-8"):
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            host = self.headers.get("Host", "localhost")
            path = self.path.split("?")[0].rstrip("/") or "/"
            if path == "/robots.txt":
                return self._send(200, "User-agent: *\nDisallow: /private\n", "text/plain")
            if kind == "acme":
                if path == "/sitemap.xml":
                    return self._send(200, SITEMAP.format(h=host), "application/xml")
                if path == "/contact":
                    return self._send(403, CHALLENGE)
                if path in ACME:
                    return self._send(200, ACME[path](host))
                return self._send(404, "<html><body><h1>404 Not Found</h1></body></html>")
            if kind == "slow":
                if path == "/":
                    return self._send(200, page("<h1>Slowco</h1><p>Slowco sells patience as a service to "
                                                "enterprises.</p><a href='/about'>About</a>", host, "Slowco"))
                time.sleep(6)
                return self._send(200, page("<p>too late</p>", host, "late"))
            return self._send(500, "boom")

    return H


class FixtureSites:
    def __init__(self):
        self.servers: dict[str, ThreadingHTTPServer] = {}

    def __enter__(self):
        for kind in ("acme", "slow"):
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(kind))
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.servers[kind] = srv
        return self

    def host(self, kind: str) -> str:
        return f"127.0.0.1:{self.servers[kind].server_address[1]}"

    def __exit__(self, *exc):
        for s in self.servers.values():
            s.shutdown()
