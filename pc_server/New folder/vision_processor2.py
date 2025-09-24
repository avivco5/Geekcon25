import cv2
import socket
import struct
import numpy as np

# UDP listen settings (must match pi_sender)
LISTEN_IP = "0.0.0.0"
LISTEN_PORT = 5005
HEADER_SIZE = 8  # 4 bytes frame_id, 2 bytes total_chunks, 2 bytes chunk_idx

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((LISTEN_IP, LISTEN_PORT))
sock.setblocking(True)

frames = {}

def udp_video_generator():
    """Yield decoded frames from Raspberry Pi UDP stream."""
    while True:
        packet, _ = sock.recvfrom(65535)
        if len(packet) < HEADER_SIZE:
            continue
        frame_id, total, idx = struct.unpack("!IHH", packet[:HEADER_SIZE])
        payload = packet[HEADER_SIZE:]

        if frame_id not in frames:
            frames[frame_id] = {"total": total, "chunks": {}}
        frames[frame_id]["chunks"][idx] = payload

        f = frames[frame_id]
        if len(f["chunks"]) == f["total"]:
            # Reassemble full JPEG
            data = b"".join(f["chunks"][i] for i in range(f["total"]))
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            del frames[frame_id]
            if frame is not None:
                yield frame

def generate_frames():
    """Flask MJPEG generator."""
    for frame in udp_video_generator():
        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        frame = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
