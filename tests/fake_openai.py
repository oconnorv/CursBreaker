"""A make-believe OpenAI on this computer: signing in with a ChatGPT plan, and reading
pages on it, the way https://developers.openai.com/siwc/token-sharing-open-source
describes both. It is strict about what it is asked, and notes everything down."""

import base64
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.hashes import SHA256

SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
MODELS = [
    {"slug": "gpt-6.2-sol", "display_name": "GPT-6.2 Sol", "visibility": "list"},
    {"slug": "gpt-6.2-new", "display_name": "GPT-6.2 New", "visibility": "list"},
    {"slug": "gpt-secret", "display_name": "Secret", "visibility": "hide"},
]
# What it doesn't accept on a plan.
UNSUPPORTED = {
    "background", "conversation", "max_output_tokens", "max_tool_calls", "metadata",
    "moderation", "multi_agent", "previous_response_id", "prompt", "prompt_cache_retention",
    "safety_identifier", "temperature", "top_logprobs", "top_p", "truncation", "user",
}


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _number(n: int) -> str:
    return _b64(n.to_bytes((n.bit_length() + 7) // 8, "big"))


class FakeOpenAI:
    """Runs until ``stop``. What it does can be changed by setting its attributes."""

    def __init__(self):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.scope = SCOPES
        self.claims: dict = {}     # put into the ID token, over what belongs there
        self.models = MODELS
        self.errors: dict = {}     # path: (status, body), given instead of an answer
        self.events: list = []     # what is streamed, instead of ``text``
        self.text = "Dear Mary,"
        self.life = 3600           # seconds that an access token is good for
        self.asked: list = []      # (path, what was sent)
        self.codes: dict = {}
        self.access = self.refresh = ""
        self.count = 0
        self.ask_first = False     # show a page where the person agrees, or doesn't
        fake = self

        class Handler(_Handler):
            openai = fake

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def to(self, path: str) -> list:
        """What was sent to one of its addresses."""
        return [sent for where, sent in self.asked if where == path]

    def new_tokens(self, client_id: str, nonce: str = "") -> dict:
        self.count += 1
        self.access, self.refresh = f"access-{self.count}", f"refresh-{self.count}"
        claims = {
            "iss": "https://auth.openai.com", "aud": client_id, "sub": "user-1",
            "email": "mary@example.org", "exp": time.time() + 3600, "nonce": nonce,
        }
        return {
            "access_token": self.access, "refresh_token": self.refresh, "token_type": "Bearer",
            "expires_in": self.life, "scope": self.scope,
            "id_token": self.signed(claims | self.claims),
        }

    def signed(self, claims: dict) -> str:
        head = _b64(json.dumps({"alg": "RS256", "kid": "k1", "typ": "JWT"}).encode())
        body = _b64(json.dumps(claims).encode())
        signature = self.key.sign(f"{head}.{body}".encode(), padding.PKCS1v15(), SHA256())
        return f"{head}.{body}.{_b64(signature)}"

    # ---- signing in ------------------------------------------------------- #
    def authorize(self, asked: dict) -> str:
        """Where the browser is sent back to, for a person who agrees."""
        assert asked["response_type"] == "code" and asked["code_challenge_method"] == "S256"
        assert set(SCOPES.split()) == set(asked["scope"].split())
        assert asked["resource"] == "https://api.openai.com/v1" or "127.0.0.1" in asked["resource"]
        assert asked["ext_agent_host_id"].startswith("urn:uuid:")
        back = urlsplit(asked["redirect_uri"])
        assert back.scheme == "http" and back.hostname == "127.0.0.1"
        new = asked["client_id"] == "dynamic_agent_client"
        assert new == ("agent_name_hint" in asked)
        answer = {"code": f"code-{len(self.codes) + 1}", "state": asked["state"], "scope": self.scope}
        client_id = "oaiapp_1" if new else asked["client_id"]
        if new:
            answer["client_id"] = client_id
        self.codes[answer["code"]] = asked | {"client_id": client_id}
        return f"{asked['redirect_uri']}?{urlencode(answer)}"

    def token(self, sent: dict) -> tuple[int, dict]:
        if sent["grant_type"] == "refresh_token":
            if sent["refresh_token"] != self.refresh or sent["client_id"] != "oaiapp_1":
                return 400, {"error": "invalid_grant", "error_description": "Not this one."}
            return 200, self.new_tokens(sent["client_id"])
        asked = self.codes.pop(sent["code"], None)
        proof = _b64(hashlib.sha256(sent["code_verifier"].encode()).digest())
        if not asked or proof != asked["code_challenge"] or any(
            sent[name] != asked[name] for name in ("client_id", "redirect_uri", "resource")
        ):
            return 400, {"error": "invalid_grant"}
        return 200, self.new_tokens(asked["client_id"], asked["nonce"])

    # ---- reading ------------------------------------------------------------ #
    def stream(self, asked: dict) -> list[dict]:
        if self.events:
            return self.events
        done = {
            "id": "resp_1", "object": "response", "status": "completed", "output": [],
            "usage": {
                "input_tokens": 1500, "output_tokens": 400, "total_tokens": 1900,
                "output_tokens_details": {"reasoning_tokens": 100},
            },
        }
        text = self.text(asked) if callable(self.text) else self.text
        half = len(text) // 2
        return [
            {"type": "response.created", "response": done | {"status": "in_progress"}},
            {"type": "response.output_text.delta", "delta": text[:half], "item_id": "m",
             "output_index": 0, "content_index": 0},
            {"type": "response.output_text.delta", "delta": text[half:], "item_id": "m",
             "output_index": 0, "content_index": 0},
            {"type": "response.completed", "response": done},
        ]


class _Handler(BaseHTTPRequestHandler):
    openai: FakeOpenAI

    def log_message(self, *args):
        pass

    def _answer(self, status: int, body=None, kind: str = "application/json", **headers):
        data = b"" if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _may(self) -> bool:
        if self.headers.get("Authorization") == f"Bearer {self.openai.access}":
            return True
        self._answer(401, {"detail": "The signed identity wasn't accepted."})
        return False

    def do_GET(self):
        fake, url = self.openai, urlsplit(self.path)
        asked = {name: value for name, (value, *_) in parse_qs(url.query).items()}
        fake.asked.append((url.path, asked))
        if url.path in fake.errors:
            self._answer(*fake.errors[url.path])
        elif url.path == "/.well-known/jwks.json":
            public = fake.key.public_key().public_numbers()
            self._answer(200, {"keys": [
                {"kid": "other", "kty": "RSA", "alg": "RS256", "e": "AQAB", "n": "AQAB"},
                {"kid": "k1", "kty": "RSA", "alg": "RS256", "use": "sig",
                 "e": _number(public.e), "n": _number(public.n)},
            ]})
        elif url.path == "/api/accounts/authorize":
            to = fake.authorize(asked)
            if fake.ask_first:
                no = f"{asked['redirect_uri']}?{urlencode({'error': 'access_denied', 'state': asked['state']})}"
                self._answer(200, (
                    "<!DOCTYPE html><title>Make-believe OpenAI</title><h1>Make-believe OpenAI</h1>"
                    f"<p><a id=yes href='{to}'>Allow</a> <a id=no href='{no}'>Don't allow</a>"
                ).encode(), "text/html; charset=utf-8")
            else:
                self._answer(302, Location=to)
        elif url.path == "/v1/models" and self._may():
            self._answer(200, {"models": fake.models})
        elif url.path != "/v1/models":
            self._answer(404, {"detail": "Not Found"})

    def do_POST(self):
        fake, path = self.openai, urlsplit(self.path).path
        sent = self.rfile.read(int(self.headers["Content-Length"])).decode()
        if path == "/v1/responses":
            sent = json.loads(sent)
        else:
            sent = {name: value for name, (value, *_) in parse_qs(sent).items()}
        fake.asked.append((path, sent))
        if path in fake.errors:
            self._answer(*fake.errors[path])
        elif path == "/api/accounts/oauth/token":
            self._answer(*fake.token(sent))
        elif path == "/api/accounts/oauth/revoke":
            assert sent["token_type_hint"] == "refresh_token" and sent["client_id"] == "oaiapp_1"
            fake.access = fake.refresh = "ended"
            self._answer(200)
        elif path == "/v1/responses" and self._may():
            wrong = UNSUPPORTED & set(sent)
            if wrong or sent.get("store") is not False or sent.get("stream") is not True:
                self._answer(400, {"error": {
                    "code": "subscription_sharing_unsupported_capability",
                    "param": next(iter(wrong), "store"), "message": "Not on a plan.",
                }})
                return
            self._answer(200, b"".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
                for event in fake.stream(sent)
            ), "text/event-stream")


def point_to(fake: FakeOpenAI, monkeypatch) -> None:
    """Have CursBreaker ask this one, and not OpenAI."""
    from cursbreaker import chatgpt_plan

    sign_in = fake.url + "/api/accounts"
    monkeypatch.setattr(chatgpt_plan, "_AUTHORIZE", sign_in + "/authorize")
    monkeypatch.setattr(chatgpt_plan, "_TOKEN", sign_in + "/oauth/token")
    monkeypatch.setattr(chatgpt_plan, "_REVOKE", sign_in + "/oauth/revoke")
    monkeypatch.setattr(chatgpt_plan, "_SIGNING_KEYS", fake.url + "/.well-known/jwks.json")
    monkeypatch.setattr(chatgpt_plan, "_API", fake.url + "/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", fake.url + "/v1")
