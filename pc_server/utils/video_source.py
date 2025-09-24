import cv2
import socket
import numpy as np
#(source="udp", udp_port=5000):
def get_video_frame(source="usb"):
    if source == "usb":
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                yield None
            else:
                yield frame
        cap.release()

    elif source == "udp":
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(('', udp_port))
        buffer_size = 65536
        print(f"Listening for UDP video on port {udp_port}")

        while True:
            try:
                packet, _ = sock.recvfrom(buffer_size)
                header_end = packet.find(b'|')
                if header_end != -1:
                    cam_id = packet[:header_end].decode('utf-8')
                    data = np.frombuffer(packet[header_end+1:], dtype=np.uint8)
                    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
                    if frame is not None:
                        print(f"Received frame from {cam_id}")
                        yield frame
                    else:
                        yield None
                else:
                    yield None
            except Exception as e:
                print(f"Error receiving UDP packet: {e}")
                yield None
    else:
        raise ValueError(f"Unknown video source: {source}")
