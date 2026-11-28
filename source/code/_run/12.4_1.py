"""TCP 帧与 UDP 数据报的本地教学实验；不作协议速度比较。"""
from contextlib import contextmanager
import socket
import struct
import threading


HOST = "127.0.0.1"
TIMEOUT = 1.0
MAX_FRAME = 1024 * 1024


def recv_exact(connection, size):
    """TCP 是字节流：recv 可能只返回一部分，EOF 也不代表消息完整。"""
    chunks = []
    remaining = size
    while remaining:
        chunk = connection.recv(min(remaining, 4096))
        if not chunk:
            raise EOFError("TCP frame ended before all bytes arrived")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_frame(connection):
    # 自定义协议：四字节无符号大端长度 + 正好 length 字节正文。
    length = struct.unpack("!I", recv_exact(connection, 4))[0]
    if length > MAX_FRAME:
        raise ValueError("TCP frame too large")
    return recv_exact(connection, length)


def send_frame(connection, payload):
    if len(payload) > MAX_FRAME:
        raise ValueError("TCP frame too large")
    connection.sendall(struct.pack("!I", len(payload)) + payload)


@contextmanager
def running_worker(serve):
    """服务器已绑定端口，再显式同步线程启动；结束时等待并传播线程错误。"""
    ready = threading.Event()
    errors = []

    def worker():
        ready.set()
        try:
            serve()
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        if not ready.wait(timeout=2):
            raise TimeoutError("local server did not become ready")
        yield
    finally:
        thread.join(timeout=3)
        if thread.is_alive():
            raise RuntimeError("local server did not stop")
    if errors:
        raise RuntimeError("local server failed") from errors[0]


def tcp_demo(payload=b"hello"):
    if len(payload) + len(b"TCP-ACK:") > MAX_FRAME:
        raise ValueError("TCP demo payload too large")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.settimeout(TIMEOUT)
        listener.bind((HOST, 0))
        listener.listen(1)
        address = listener.getsockname()

        def serve():
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(TIMEOUT)
                send_frame(connection, b"TCP-ACK:" + recv_frame(connection))

        with running_worker(serve):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
                client.settimeout(TIMEOUT)
                client.connect(address)
                send_frame(client, payload)
                return recv_frame(client)


def udp_request(address, payload, timeout=TIMEOUT):
    if address[0] != HOST:
        raise ValueError("this experiment only uses 127.0.0.1")
    if len(payload) > 1024:
        raise ValueError("UDP demo payload must be at most 1024 bytes")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
        client.settimeout(timeout)
        client.sendto(payload, address)
        data, peer = client.recvfrom(65535)
        if peer != address:
            raise ValueError("unexpected UDP peer")
        return data


def udp_demo(payload=b"hello"):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
        server.settimeout(TIMEOUT)
        server.bind((HOST, 0))
        address = server.getsockname()

        def serve():
            data, peer = server.recvfrom(65535)
            server.sendto(b"UDP-ACK:" + data, peer)

        with running_worker(serve):
            return udp_request(address, payload)


def main():
    print("TCP 完整帧:", tcp_demo())
    print("UDP 本地回显:", udp_demo())
    # 保持端口绑定但不回复，确定性模拟丢包/无响应；不依赖空闲端口或 ICMP。
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as silent_peer:
        silent_peer.bind((HOST, 0))
        try:
            udp_request(silent_peer.getsockname(), b"hello", timeout=0.1)
        except socket.timeout:
            print("UDP timeout: 在 0.1 秒接收超时后退出，不无限等待")
    print("仅本机语义演示，不是性能对比或真实服务验证。")
    print("TCP 有序字节流仍需应用层分帧；UDP 数据报不保证送达或顺序。")
    print("socket 超时限制单次阻塞操作，不是总期限；本例不实现熔断或 UDP 重传。")


if __name__ == "__main__":
    main()
