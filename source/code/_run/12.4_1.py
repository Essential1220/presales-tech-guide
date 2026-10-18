import socket, threading

# ── TCP：先建连接（三次握手），再可靠传输 ──────────
def tcp_server():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)   # SOCK_STREAM = TCP
    s.bind(("127.0.0.1", 9001)); s.listen(1)
    conn, _ = s.accept()                                    # 等客户端"握手"成功
    data = conn.recv(1024)                                  # 保证有序、不丢
    conn.sendall(b"TCP-ACK:" + data)                        # 应答
    conn.close()

def tcp_client():
    c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    c.connect(("127.0.0.1", 9001))                          # 三次握手发生在这
    c.sendall(b"hello")
    print("TCP 收到:", c.recv(1024))                        # b"TCP-ACK:hello"

# ── UDP：不建连接，发出去就不管 ─────────────────────
def udp_demo():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)    # SOCK_DGRAM = UDP
    s.sendto(b"hello", ("127.0.0.1", 9002))                 # 无握手、无重传
    data, _ = s.recvfrom(1024)                              # 可能丢、可能乱序

threading.Thread(target=tcp_server, daemon=True).start()
tcp_client()
# TCP：可靠但慢（握手+确认+重传）→ 支付、下单、文件
# UDP：快但可能丢 → 直播、语音、DNS 查询；丢了就丢下一帧
