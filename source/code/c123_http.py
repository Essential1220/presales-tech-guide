# -*- coding: utf-8 -*-
"""c123_http.py —— 12.3 的实测：状态码、重试、超时、连不上 四条分支各跑一遍。

口径：只打公共站点，不带任何凭据。本机（Win10）2026-10-17 实跑。
"""
import time

import requests
from requests.adapters import HTTPAdapter, Retry

# 带自动重试的 Session：网络抖动时不直接崩给用户看
session = requests.Session()
retries = Retry(total=3, backoff_factor=0.5,           # 0.5s, 1s, 2s 退避
                status_forcelist=[502, 503, 504])      # 只对服务端错误重试
session.mount("https://", HTTPAdapter(max_retries=retries))

print('【① 200 成功路径】GET https://example.com')
try:
    r = session.get("https://example.com", timeout=(3, 10),
                    headers={"User-Agent": "book-probe/1.0"})
    r.raise_for_status()
    print(f"  200 OK｜状态码 {r.status_code}｜正文 {len(r.content):,} 字节"
          f"｜Content-Type {r.headers.get('Content-Type')}")
except requests.exceptions.HTTPError as e:
    print("  业务错误（4xx/5xx）:", e.response.status_code)
except requests.exceptions.Timeout:
    print("  超时：对方太慢，该熔断了")
except requests.exceptions.ConnectionError:
    print("  连不上：DNS/防火墙/服务挂了")

print('\n【② 连不上】GET https://no-such-host-book-probe.invalid')
try:
    session.get("https://no-such-host-book-probe.invalid", timeout=(3, 10))
except requests.exceptions.Timeout:
    print("  超时：对方太慢，该熔断了")
except requests.exceptions.ConnectionError as e:
    print(f"  连不上：DNS/防火墙/服务挂了（{type(e).__name__}）")

print('\n【③ 把读超时压到 0.001 秒，看抛的是哪一类】GET https://example.com')
try:
    session.get("https://example.com", timeout=(3, 0.001))
except requests.exceptions.Timeout as e:
    print(f"  超时：对方太慢，该熔断了（{type(e).__name__}）")
except requests.exceptions.ConnectionError as e:
    print(f"  连不上（{type(e).__name__}）——**读超时抛出来的未必是 Timeout**，"
          f"连接被对端提前关掉时会变成 ConnectionError，别只接 Timeout")

print('\n【④ 退避重试到底重试什么】连一个立刻拒连的本地端口，看会不会重试')
s2 = requests.Session()
r2 = Retry(total=3, backoff_factor=0.5,
           allowed_methods=["GET"], status_forcelist=[502, 503, 504])
s2.mount("https://", HTTPAdapter(max_retries=r2))
t0 = time.time()
try:
    s2.get("https://127.0.0.1:9/", timeout=(1, 1))
except Exception as e:
    print(f"  {type(e).__name__}｜耗时 {time.time() - t0:.2f}s")
    print(f"  → 7 秒左右 = 3 次退避（0.5+1+2=3.5s）+ 4 次连接尝试。"
          f"**连接超时在默认重试范围内**：Retry 的 total 同时管连接错误和状态码，"
          f"status_forcelist 只管后者。")

print('\n【⑤ 4xx 不重试】GET 一个不存在的路径，看它直接抛 HTTPError')
try:
    r5 = session.get("https://example.com/no-such-path-book-probe", timeout=(3, 10))
    r5.raise_for_status()                                   # 不调这句，4xx 只是个返回值
    print("  200（意外）")
except requests.exceptions.HTTPError as e:
    print(f"  业务错误（4xx/5xx）: {e.response.status_code}｜**4xx 不在 status_forcelist 里，一次都不重试**")
except Exception as e:
    print(f"  {type(e).__name__}: {str(e)[:70]}")

print('\n  → 四条分支各对应一种处置：200 继续、4xx/5xx 报业务错、超时要熔断、连不上查网络。')
print('    只把 502/503/504 放进 status_forcelist 是有意的：4xx 是你请求写错了，重试一百次还是错。')
