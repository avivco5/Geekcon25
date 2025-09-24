import socket
import json
import pygame

UDP_PORT = 6000
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", UDP_PORT))

pygame.init()
screen = pygame.display.set_mode((400, 200))
pygame.display.set_caption("Angle Viewer")
font = pygame.font.SysFont(None, 48)
clock = pygame.time.Clock()

angle = 0
print(f"Listening for angles on UDP {UDP_PORT}...")

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    try:
        data, _ = sock.recvfrom(1024)
        msg = json.loads(data.decode("utf-8"))
        angle = msg.get("angle", 0)
        print(f"📥 Angle={angle}")
    except BlockingIOError:
        pass
    except Exception as e:
        print("Invalid packet:", e)

    screen.fill((30, 30, 30))
    txt = font.render(f"Angle: {angle:.1f}", True, (255, 255, 0))
    screen.blit(txt, (50, 80))
    pygame.display.flip()
    clock.tick(30)

pygame.quit()
