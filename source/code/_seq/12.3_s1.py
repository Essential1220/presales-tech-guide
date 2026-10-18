import requests
from requests.adapters import HTTPAdapter, Retry

# 带自动重试的 Session：网络抖动时不直接崩给用户看
session = requests.Session()
retries = Retry(total=3, backoff_factor=0.5,           # 0.5s, 1s, 2s 退避
                status_forcelist=[502, 503, 504])      # 只对服务端错误重试
session.mount("https://", HTTPAdapter(max_retries=retries))

try:
    r = session.get("https://api.example.com/orders/1",
                    timeout=(3, 10),                    # 连接 3s / 读 10s 超时
                    headers={"Authorization": "Bearer $TOKEN"})
    r.raise_for_status()                                # 4xx/5xx 抛异常
    print("200 OK:", r.json())
except requests.exceptions.HTTPError as e:
    print("业务错误（4xx/5xx）:", e.response.status_code)   # 401 没权限 404 不存在 429 限流
except requests.exceptions.Timeout:
    print("超时：对方太慢，该熔断了")                       # 不要无限等
except requests.exceptions.ConnectionError:
    print("连不上：DNS/防火墙/服务挂了")
# HTTPS = HTTP + TLS：抓包只能看到密文，证书校验失败宁可不连——别关 verify
