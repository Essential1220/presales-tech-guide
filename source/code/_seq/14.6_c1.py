import secrets

AUTH_SERVER = "https://sso.company.com"
CLIENT_ID, CLIENT_SECRET, REDIRECT = "crm-web", "****", "https://crm.company.com/callback"

# 演示版 token 接口：真实项目换成 requests.post(url, data=data).json()
def http_post(url, data):
    assert url.endswith("/token") and data["grant_type"] == "authorization_code"
    return {"access_token": secrets.token_urlsafe(24), "expires_in": 3600}

# ① 用户点"登录"→ 跳到统一认证中心（带防 CSRF 的 state）
state = secrets.token_urlsafe(16)
auth_url = (f"{AUTH_SERVER}/authorize?response_type=code"
            f"&client_id={CLIENT_ID}&redirect_uri={REDIRECT}&state={state}")
print("跳转到:", auth_url)

# ② 用户在 SSO 页面完成认证，带 code 跳回业务系统
code = "授权码（回调 URL 上拿到）"

# ③ 业务系统后台拿 code 换 token（不经过浏览器，安全）
tok = http_post(f"{AUTH_SERVER}/token", data={
    "grant_type": "authorization_code", "code": code,
    "redirect_uri": REDIRECT,
    "client_id": CLIENT_ID, "client_secret": CLIENT_SECRET,
})
access_token = tok["access_token"]

# ④ 以后每次请求带 token，SSO 和各业务系统都能验明身份
print("已登录，令牌前 20 位:", access_token[:20])
# token 有过期时间 + 可刷新：用户无感续期，退出即全端退出
# 所有业务系统只认 token 不存密码——密码只在 SSO 一处，泄露面缩小一个量级
