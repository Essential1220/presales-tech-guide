import hmac, hashlib, base64, json, time

def b64(data):
    return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()

SECRET = b"server-side-secret"          # 只有服务端知道

# ── 签发 JWT：header.payload.signature 三段 ─────────
header  = b64({"alg": "HS256", "typ": "JWT"})
payload = b64({"sub": "10086", "role": "admin", "exp": int(time.time()) + 3600})
msg = f"{header}.{payload}".encode()
sig = base64.urlsafe_b64encode(
    hmac.new(SECRET, msg, hashlib.sha256).digest()).rstrip(b"=").decode()
jwt = f"{header}.{payload}.{sig}"
print("JWT:", jwt[:50], "...")

# ── 验签：签名对得上才认 payload ────────────────────
def verify(jwt):
    h, p, s = jwt.split(".")
    expect = base64.urlsafe_b64encode(
        hmac.new(SECRET, f"{h}.{p}".encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
    if not hmac.compare_digest(s, expect):
        return "签名被篡改，拒绝访问"               # 改 payload 一个字就会走到这
    claims = json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)))
    return f"身份可信: {claims['sub']} role={claims['role']}"

print(verify(jwt))
print(verify(jwt.replace("admin", "super")))
# 传输层再套 HTTPS（见 12.3）；令牌过短的 exp 是常见漏洞——过期时间必须设
