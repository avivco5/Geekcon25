import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(BASE_DIR, 'logs')
SYSTEM_LOG = os.path.join(LOG_DIR, 'system.log')

os.makedirs(LOG_DIR, exist_ok=True)

def log_event(message):
    timestamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    with open(SYSTEM_LOG, "a", encoding="utf-8") as log_file:
        log_file.write(f"{timestamp} {message}\n")
    print(f"{timestamp} {message}")