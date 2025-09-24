# dynamic_path_planner.py
"""
Dynamic path planner utilities.

פונקציות עיקריות:
- plan_dynamic_path(robot_pos, target_pos, frame_shape, obstacles=None)
- create_grid_map(image_shape, obstacles)
- check_line_collision(p1,p2,obstacles,img_shape)

תמיכה במבני obstacles:
1) absolute pixel coords: dicts עם 'x1','y1','x2','y2'
2) normalized YOLO style: dicts עם 'x','y','width','height' (0..1, ביחס לרוחב/גובה)
"""

import os
import json
import math
import heapq
from typing import List, Tuple, Optional

# GRID granularity (גדל/דיוק של תכנון הנתיב)
GRID_SIZE = 50  # אפשר להקטין/להגדיל לפי דיוק ומהירות רצויה

# אפשרויות - נתיב ברירת מחדל לקובץ מכשולים
CANDIDATE_OBSTACLE_PATHS = [
    os.path.join(os.path.dirname(__file__), "obstacles_yolo.json"),
    os.path.join(os.path.dirname(__file__), "assets", "photos", "obstacles_yolo.json"),
    os.path.join(os.getcwd(), "assets", "photos", "obstacles_yolo.json"),
    os.path.join(os.getcwd(), "obstacles_yolo.json"),
]


def safe_load_obstacles(path: Optional[str] = None) -> List[dict]:
    """נסה לטעון רשימת מכשולים (list of dicts). אם לא נמצא - החזר []"""
    paths = [path] if path else []
    paths.extend(p for p in CANDIDATE_OBSTACLE_PATHS if p not in paths)
    for p in paths:
        try:
            if not p:
                continue
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                # נתמקד בשדה 'obstacles' אם קיים, אחרת נחזיר את כל המטרה אם היא רשימה
                if isinstance(data, dict) and "obstacles" in data:
                    return data["obstacles"]
                if isinstance(data, list):
                    return data
        except Exception:
            continue
    return []


# טען מכשולים במידת האפשר (אפשר לעדכן את obstacles בריצה על ידי העברת ארגומנט ל-plan_dynamic_path)
_GLOBAL_OBSTACLES = safe_load_obstacles()


# ----------------- גזירת פונקציות עזר -----------------

def clamp(v, a, b):
    return max(a, min(b, v))


def pixel_to_grid(pt: Tuple[int, int], img_shape: Tuple[int, int], grid_size: int = GRID_SIZE) -> Tuple[int, int]:
    """המר נקודת פיקסלים (x,y) לגריד (gx,gy)"""
    x, y = int(pt[0]), int(pt[1])
    h, w = img_shape[:2]
    if w <= 0 or h <= 0:
        return (0, 0)
    gx = int(x / w * grid_size)
    gy = int(y / h * grid_size)
    gx = clamp(gx, 0, grid_size - 1)
    gy = clamp(gy, 0, grid_size - 1)
    return gx, gy


def grid_to_pixel(cell: Tuple[int, int], img_shape: Tuple[int, int], grid_size: int = GRID_SIZE) -> Tuple[int, int]:
    """המר מרכז תא גריד חזרה לנקודת פיקסלים (x,y) - החזרת מרכז התא"""
    gx, gy = cell
    h, w = img_shape[:2]
    cx = int((gx + 0.5) / grid_size * w)
    cy = int((gy + 0.5) / grid_size * h)
    cx = clamp(cx, 0, w - 1)
    cy = clamp(cy, 0, h - 1)
    return cx, cy


def rect_from_obs(obs: dict, img_shape: Tuple[int, int]) -> Optional[Tuple[Tuple[int,int], Tuple[int,int]]]:
    """המרת אובייקט מכשול לפורמט rect ((x1,y1),(x2,y2)) בפיקסלים"""
    h, w = img_shape[:2]
    if 'x1' in obs and 'y1' in obs and 'x2' in obs and 'y2' in obs:
        try:
            x1 = int(obs['x1'])
            y1 = int(obs['y1'])
            x2 = int(obs['x2'])
            y2 = int(obs['y2'])
        except Exception:
            return None
    elif 'x' in obs and 'y' in obs and 'width' in obs and 'height' in obs:
        try:
            x1 = int(obs['x'] * w)
            y1 = int(obs['y'] * h)
            x2 = int((obs['x'] + obs['width']) * w)
            y2 = int((obs['y'] + obs['height']) * h)
        except Exception:
            return None
    else:
        return None

    # normalize order & clamp
    x1, x2 = sorted([clamp(x1, 0, w), clamp(x2, 0, w)])
    y1, y2 = sorted([clamp(y1, 0, h), clamp(y2, 0, h)])
    if x2 <= x1 or y2 <= y1:
        return None
    return ((x1, y1), (x2, y2))


def line_intersect(p1, p2, p3, p4) -> bool:
    """בדיקת חיתוך מקטעים (p1-p2) ו-(p3-p4) באמצעות כיוון (orientation)"""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a, b, c):
        # האם b בתוך תיבת a-c?
        return (min(a[0], c[0]) <= b[0] <= max(a[0], c[0]) and
                min(a[1], c[1]) <= b[1] <= max(a[1], c[1]))

    o1 = orient(p1, p2, p3)
    o2 = orient(p1, p2, p4)
    o3 = orient(p3, p4, p1)
    o4 = orient(p3, p4, p2)

    if o1 == 0 and on_segment(p1, p3, p2): return True
    if o2 == 0 and on_segment(p1, p4, p2): return True
    if o3 == 0 and on_segment(p3, p1, p4): return True
    if o4 == 0 and on_segment(p3, p2, p4): return True

    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def line_intersects_rect(p1: Tuple[int,int], p2: Tuple[int,int], rect: Tuple[Tuple[int,int], Tuple[int,int]]) -> bool:
    """בדוק האם קו (p1-p2) חוצה מלבן צירי (rect)"""
    (rx1, ry1), (rx2, ry2) = rect
    # אם אחד הקצוות בתוך המלבן -> חיתוך
    if rx1 <= p1[0] <= rx2 and ry1 <= p1[1] <= ry2: return True
    if rx1 <= p2[0] <= rx2 and ry1 <= p2[1] <= ry2: return True

    # בדוק חיתוך מול כל אחד מארבעת צדי המלבן
    edges = [
        ((rx1, ry1), (rx2, ry1)),
        ((rx2, ry1), (rx2, ry2)),
        ((rx2, ry2), (rx1, ry2)),
        ((rx1, ry2), (rx1, ry1)),
    ]
    for e1, e2 in edges:
        if line_intersect(p1, p2, e1, e2):
            return True
    return False


# ----------------- פונקציות פומביות -----------------

def create_grid_map(image_shape: Tuple[int,int], obstacles: List[dict]) -> List[List[int]]:
    """
    בונה GRID_SIZE x GRID_SIZE מטריצה שבה 1 = חסום, 0 = חופשי.
    מקבל תמונה בגודל image_shape והרשימה obstacles (כתובת או פורמט).
    """
    grid = [[0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    img_h, img_w = image_shape[:2]

    for obs in (obstacles or []):
        rect = rect_from_obs(obs, image_shape)
        if rect is None:
            continue
        (x1, y1), (x2, y2) = rect

        # המרה לגריד
        gx1 = int(x1 / max(1, img_w) * GRID_SIZE)
        gy1 = int(y1 / max(1, img_h) * GRID_SIZE)
        gx2 = int(x2 / max(1, img_w) * GRID_SIZE)
        gy2 = int(y2 / max(1, img_h) * GRID_SIZE)

        gx1 = clamp(gx1, 0, GRID_SIZE)
        gx2 = clamp(gx2, 0, GRID_SIZE)
        gy1 = clamp(gy1, 0, GRID_SIZE)
        gy2 = clamp(gy2, 0, GRID_SIZE)

        if gx2 <= gx1 or gy2 <= gy1:
            continue

        for gy in range(gy1, gy2):
            for gx in range(gx1, gx2):
                if 0 <= gy < GRID_SIZE and 0 <= gx < GRID_SIZE:
                    grid[gy][gx] = 1

    return grid


def check_line_collision(p1: Tuple[int,int], p2: Tuple[int,int], obstacles: List[dict], img_shape: Tuple[int,int]) -> bool:
    """
    החזרת True אם הקו בין p1 ו-p2 חוצה אחד מהמכשולים.
    p1,p2 בפיקסלים.
    """
    for obs in (obstacles or []):
        rect = rect_from_obs(obs, img_shape)
        if rect is None:
            continue
        if line_intersects_rect(p1, p2, rect):
            return True
    return False


# ---------- A* על הגריד ----------

def astar_search(grid: List[List[int]], start: Tuple[int,int], goal: Tuple[int,int]) -> List[Tuple[int,int]]:
    """
    A* שמחזיר רשימת תאי גריד (gx,gy) מה-start ל-goal.
    תומך בתנועה 8-כיוונית.
    """
    h = lambda a, b: math.hypot(a[0]-b[0], a[1]-b[1])

    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0

    sx, sy = start
    gx, gy = goal
    if not (0 <= sx < cols and 0 <= sy < rows and 0 <= gx < cols and 0 <= gy < rows):
        return []

    if grid[sy][sx] == 1 or grid[gy][gx] == 1:
        return []

    open_set = []
    heapq.heappush(open_set, (0 + h(start, goal), 0, start, None))  # (f, g, node, parent)
    came_from = {}
    gscore = {start: 0}
    closed = set()

    moves = [(-1, -1), (0, -1), (1, -1),
             (-1,  0),          (1,  0),
             (-1,  1), (0,  1), (1,  1)]

    while open_set:
        f, g, current, parent = heapq.heappop(open_set)
        if current in closed:
            continue
        came_from[current] = parent
        if current == goal:
            # שחזור נתיב
            path = []
            node = current
            while node is not None:
                path.append(node)
                node = came_from.get(node)
            path.reverse()
            return path
        closed.add(current)

        cx, cy = current
        for dx, dy in moves:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < cols and 0 <= ny < rows):
                continue
            if grid[ny][nx] == 1:
                continue
            tentative_g = g + math.hypot(dx, dy)
            neigh = (nx, ny)
            if tentative_g < gscore.get(neigh, float('inf')):
                gscore[neigh] = tentative_g
                heapq.heappush(open_set, (tentative_g + h(neigh, goal), tentative_g, neigh, current))

    return []


def plan_dynamic_path(robot_pos: Tuple[int,int], target_pos: Tuple[int,int], frame_shape: Tuple[int,int],
                      obstacles: Optional[List[dict]] = None) -> List[Tuple[int,int]]:
    """
    תכנון מסלול דינמי:
    - robot_pos, target_pos בפיקסלים (x,y)
    - frame_shape = frame.shape (h,w,...)
    - obstacles: רשימת dicts (אם None, נטען מה-global)
    מחזיר רשימת נקודות (פיקסלים) שמהוות את הנתיב, או [] אם לא נמצא נתיב.
    """
    if obstacles is None:
        obstacles = _GLOBAL_OBSTACLES or []

    img_h, img_w = frame_shape[:2]

    # בדיקה מיידית: האם ניתן ללכת בקו ישר (ללא מכשול)?
    try:
        if not check_line_collision(robot_pos, target_pos, obstacles, frame_shape):
            # החזר קו ישיר (נקודות התחלה וסוף)
            return [robot_pos, target_pos]
    except Exception:
        # במידה ויש שגיאה בבדיקת קווים - המשך ל-A*
        pass

    # בנה גריד מהמכשולים
    grid = create_grid_map(frame_shape, obstacles)

    # המרת מיקום לפיקסלים -> תאי גריד
    start_cell = pixel_to_grid(robot_pos, frame_shape, GRID_SIZE)
    goal_cell = pixel_to_grid(target_pos, frame_shape, GRID_SIZE)

    # אם התחלה/סוף זהים — החזר נקודה אחת
    if start_cell == goal_cell:
        return [robot_pos]

    # ריצת A*
    path_cells = astar_search(grid, start_cell, goal_cell)
    if not path_cells:
        return []

    # המר כל תא לנקודת פיקסלים (מרכז התא)
    path_pixels = [grid_to_pixel(cell, frame_shape, GRID_SIZE) for cell in path_cells]
    # ודא שהנקודה הראשונה היא תמיד מיקום הרובוט במדויק (לא חייב להיות מרכז תא)
    if len(path_pixels) > 0:
        path_pixels[0] = (int(robot_pos[0]), int(robot_pos[1]))
    return path_pixels


# אם תרצה לבדוק מהר מתוך מודול זה:
if __name__ == "__main__":
    # דוגמה מהירה לבדיקה
    frame_shape = (480, 640, 3)
    robot = (100, 100)
    target = (520, 360)
    obs = [
        {"x": 0.4, "y": 0.3, "width": 0.2, "height": 0.3},  # normalized YOLO style
        {"x1": 300, "y1": 200, "x2": 350, "y2": 260},      # absolute
    ]
    path = plan_dynamic_path(robot, target, frame_shape, obstacles=obs)
    print("Planned path points:", path)
