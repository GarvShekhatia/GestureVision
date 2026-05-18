"""
✋ Hand Gesture FX — College Project
Effects: Particle Burst | Finger Trails | Gesture Filters
Stack: Python + OpenCV + MediaPipe 0.10+ (Tasks API)

Controls:
  Q  → Quit        1 → Particles only
  2  → Trails only  3 → Filters only
  4  → ALL effects  C → Clear  S → Screenshot
"""
print("SCRIPT STARTED")
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import random, time, os, urllib.request

# ── Hard-coded hand connections (zero mp.solutions dependency) ──
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

CAM_W, CAM_H   = 1280, 720
TRAIL_LEN      = 40
PARTICLE_LIFE  = 10
SCREENSHOT_DIR = "screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

FINGERTIPS = [4, 8, 12, 16, 20]
FINGER_COLORS = [
    (0, 200, 255),
    (255, 80,  80),
    (80, 255, 130),
    (200, 80, 255),
    (255, 200,  0),
]


class Particle:
    def __init__(self, x, y, color):
        angle = random.uniform(0, 2 * np.pi)
        speed = random.uniform(2, 7)
        self.x, self.y   = float(x), float(y)
        self.vx           = np.cos(angle) * speed
        self.vy           = np.sin(angle) * speed
        self.life = self.max_life = PARTICLE_LIFE
        self.color        = color
        self.radius       = random.randint(2, 5)

    def update(self):
        self.x += self.vx; self.y += self.vy
        self.vy += 0.15;   self.vx *= 0.97
        self.life -= 1

    def draw(self, canvas):
        if self.life <= 0: return
        a = self.life / self.max_life
        r = max(1, int(self.radius * a))
        c = tuple(int(ch * a) for ch in self.color)
        cv2.circle(canvas, (int(self.x), int(self.y)), r, c, -1)


class TrailSystem:
    def __init__(self):
        self.trails = {i: [] for i in range(5)}

    def update(self, positions):
        for i, pos in enumerate(positions):
            if pos:
                self.trails[i].append(pos)
                if len(self.trails[i]) > TRAIL_LEN:
                    self.trails[i].pop(0)
            elif self.trails[i]:
                self.trails[i].pop(0)

    def draw(self, canvas):
        for i, pts in self.trails.items():
            if len(pts) < 2: continue
            col = FINGER_COLORS[i]
            for j in range(1, len(pts)):
                a = j / len(pts)
                cv2.line(canvas, pts[j-1], pts[j],
                         tuple(int(c*a) for c in col),
                         max(1, int(5*a)), cv2.LINE_AA)
            cv2.circle(canvas, pts[-1], 6,  col, -1, cv2.LINE_AA)
            cv2.circle(canvas, pts[-1], 10, col,  1, cv2.LINE_AA)

    def clear(self):
        self.trails = {i: [] for i in range(5)}


def detect_gesture(lm, handedness="Right"):
    def up(tip, pip): return lm[tip].y < lm[pip].y
    fingers = [
        lm[4].x < lm[3].x if handedness == "Right" else lm[4].x > lm[3].x,
        up(8,6), up(12,10), up(16,14), up(20,18),
    ]
    n = sum(fingers)
    if n == 0:                                            return "FIST",       (0,0,255)
    if n == 5:                                            return "OPEN HAND",  (0,255,0)
    if fingers[1] and not any(fingers[2:]):               return "POINTING",   (255,200,0)
    if fingers[1] and fingers[2] and not any(fingers[3:]):return "PEACE",      (0,255,200)
    if fingers[0] and not any(fingers[1:]):               return "THUMBS UP",  (0,165,255)
    if fingers[4] and not any(fingers[1:4]):              return "PINKY",      (255,0,200)
    return f"{n} FINGERS", (200,200,200)


def draw_skeleton(frame, lm, w, h):
    for a, b in HAND_CONNECTIONS:
        x0,y0 = int(lm[a].x*w), int(lm[a].y*h)
        x1,y1 = int(lm[b].x*w), int(lm[b].y*h)
        cv2.line(frame, (x0,y0), (x1,y1), (60,200,60), 2, cv2.LINE_AA)
    for l in lm:
        cx,cy = int(l.x*w), int(l.y*h)
        cv2.circle(frame, (cx,cy), 4, (255,255,255), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx,cy), 4, (0,180,0),      1, cv2.LINE_AA)


def apply_filter(frame, gesture, cx, cy):
    ov = frame.copy()
    if "FIST" in gesture:
        cv2.circle(ov, (cx,cy), 220, (0,0,200), 60)
        frame = cv2.addWeighted(ov, 0.3, frame, 0.7, 0)
    elif "OPEN" in gesture:
        for r,c in [(200,(0,255,0)),(160,(0,200,255)),(120,(255,100,0))]:
            cv2.circle(ov, (cx,cy), r, c, 3, cv2.LINE_AA)
        frame = cv2.addWeighted(ov, 0.5, frame, 0.5, 0)
    elif "PEACE" in gesture:
        tint = np.full_like(frame, (100,200,0))
        frame = cv2.addWeighted(frame, 0.85, tint, 0.15, 0)
    elif "POINTING" in gesture:
        mask = np.zeros(frame.shape[:2], np.float32)
        cv2.circle(mask, (cx,cy), 180, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (201,201), 0)
        mask = np.clip(mask+0.3, 0, 1)
        frame = (frame * mask[:,:,np.newaxis]).astype(np.uint8)
    elif "THUMBS" in gesture:
        tint = np.full_like(frame, (0,200,255))
        frame = cv2.addWeighted(frame, 0.8, tint, 0.2, 0)
    return frame


def draw_hud(frame, gesture, g_color, mode, fps):
    h, w = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0,0), (w,48), (0,0,0), -1)
    frame = cv2.addWeighted(bar, 0.5, frame, 0.5, 0)
    labels = {1:"PARTICLES",2:"TRAILS",3:"FILTERS",4:"ALL FX"}
    cv2.putText(frame, f"FPS:{fps:.0f}",       (10,32),      cv2.FONT_HERSHEY_SIMPLEX,0.7,(180,180,180),1,cv2.LINE_AA)
    cv2.putText(frame, f"MODE:{labels[mode]}", (w//2-80,32), cv2.FONT_HERSHEY_SIMPLEX,0.7,(200,200,80), 1,cv2.LINE_AA)
    cv2.putText(frame, "1/2/3/4 C S Q",        (w-160,32),   cv2.FONT_HERSHEY_SIMPLEX,0.5,(120,120,120),1,cv2.LINE_AA)
    if gesture:
        cv2.rectangle(frame, (0,h-55),(320,h),(0,0,0),-1)
        cv2.putText(frame, gesture, (10,h-18), cv2.FONT_HERSHEY_DUPLEX,1.0,g_color,2,cv2.LINE_AA)
    return frame


def main():
    import os
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(BASE_DIR, "hand_landmarker.task")


    if not os.path.exists(model_path):
        print("model not found")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
            model_path)
        print("Model ready!")

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    print("OPENING CAMERA")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Camera not detected")
        exit()
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    particles, trail_sys = [], TrailSystem()
    mode, sc_idx, frame_ts = 4, 0, 0
    prev_t = time.time()
    print("Started! Press Q to quit.")
    
    global latest_gesture
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        now    = time.time()
        fps    = 1.0 / max(now - prev_t, 1e-6)
        prev_t = now

        frame_ts += 33
        mp_img   = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result   = detector.detect_for_video(mp_img, frame_ts)

        fx = np.zeros_like(frame)
        gesture, g_color = "", (255,255,255)

        if result.hand_landmarks:
            for idx, lm in enumerate(result.hand_landmarks):
                handed = "Right"
                if result.handedness and idx < len(result.handedness):
                    handed = result.handedness[idx][0].display_name

                draw_skeleton(frame, lm, w, h)
                gesture, g_color = detect_gesture(lm, handed)
                
                latest_gesture = gesture

                cx = int(np.mean([l.x for l in lm]) * w)
                cy = int(np.mean([l.y for l in lm]) * h)
                tips = [(int(lm[t].x*w), int(lm[t].y*h)) for t in FINGERTIPS]

                if mode in (1,4):
                    for i,(tx,ty) in enumerate(tips):
                        for _ in range(4):
                            particles.append(Particle(tx,ty,FINGER_COLORS[i]))

                if mode in (2,4): trail_sys.update(tips)
                if mode in (3,4): frame = apply_filter(frame, gesture, cx, cy)
        else:
            trail_sys.update([None]*5)

        if mode in (1,4):
            alive = []
            for p in particles:
                p.update()
                if p.life > 0:
                    p.draw(fx); alive.append(p)
            particles = alive

        if mode in (2,4): trail_sys.draw(fx)

        frame = cv2.add(frame, fx)
        frame = draw_hud(frame, gesture, g_color, mode, fps)
        cv2.imshow("Hand Gesture FX", frame)

        k = cv2.waitKey(1) & 0xFF
        if   k == ord('q'): break
        elif k == ord('1'): mode=1
        elif k == ord('2'): mode=2
        elif k == ord('3'): mode=3
        elif k == ord('4'): mode=4
        elif k == ord('c'): trail_sys.clear(); particles.clear()
        elif k == ord('s'):
            p = os.path.join(SCREENSHOT_DIR, f"fx_{sc_idx:04d}.png")
            cv2.imwrite(p, frame); print(f"Saved {p}"); sc_idx+=1

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
