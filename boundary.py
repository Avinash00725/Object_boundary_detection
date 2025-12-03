import cv2
import numpy as np
import time
import math

GUN_IMAGE = "gun.jpeg"
FRAME_W, FRAME_H = 640, 480
THRESH_SAFE = 0.6
THRESH_WARNING = 0.3

def skin_mask(frame):
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 135, 85], np.uint8)
    upper = np.array([255, 180, 135], np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def largest_contour(mask, min_area=2000):
    contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    if cv2.contourArea(contours[0]) < min_area:
        return None
    return contours[0]

def fingertip_from_contour(contour):
    """Farthest point from centroid → fingertip"""
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return None, None
    cx = int(M["m10"]/M["m00"])
    cy = int(M["m01"]/M["m00"])
    centroid = np.array([cx, cy])

    pts = contour.reshape(-1,2)
    dists = np.linalg.norm(pts - centroid, axis=1)
    fingertip = tuple(pts[np.argmax(dists)])
    return fingertip, (cx,cy)

def point_to_rect_dist(pt, tl, br):
    x, y = pt
    left, top = tl
    right, bottom = br

    if left <= x <= right and top <= y <= bottom:
        return 0.0  # inside
    dx = max(left - x, 0, x - right)
    dy = max(top - y, 0, y - bottom)
    return math.hypot(dx, dy)

def main():
    gun_img = cv2.imread(GUN_IMAGE)
    if gun_img is None:
        print("ERROR: gun.jpg not found!")
        return
    gun_img = cv2.resize(gun_img, (200, 120))

    cap = cv2.VideoCapture(0)
    cap.set(3, FRAME_W)
    cap.set(4, FRAME_H)
    gw, gh = gun_img.shape[1], gun_img.shape[0]
    cx, cy = FRAME_W//2, FRAME_H//2
    tl = (cx - gw//2, cy - gh//2)
    br = (cx + gw//2, cy + gh//2)

    prev_time = time.time()
    fps = 0
    flash_timer = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))
        frame[tl[1]:br[1], tl[0]:br[0]] = gun_img
        mask = skin_mask(frame)
        cnt = largest_contour(mask)

        state = "SAFE"
        fingertip = None

        if cnt is not None:
            # Fingertip detection
            fingertip, centroid = fingertip_from_contour(cnt)
            x,y,w,h = cv2.boundingRect(cnt)
            hand_diag = math.hypot(w,h)

            if fingertip:
                fx,fy = fingertip
                cv2.circle(frame, fingertip, 7, (255,0,255), -1)
                cv2.circle(frame, centroid, 5, (0,255,255), -1)

                # Distance to gun rectangle
                d = point_to_rect_dist(fingertip, tl, br)
                dist_ratio = d/hand_diag

                if d == 0 or dist_ratio <= THRESH_WARNING:
                    state = "DANGER"
                elif dist_ratio <= THRESH_SAFE:
                    state = "WARNING"
                else:
                    state = "SAFE"

                # Draw line from fingertip to boundary
                rx = min(max(fx, tl[0]), br[0])
                ry = min(max(fy, tl[1]), br[1])
                cv2.line(frame, (fx,fy), (rx,ry), (150,150,150), 1)

            cv2.drawContours(frame, [cnt], -1, (0,255,0), 2)
        if state == "SAFE":
            color = (0,255,0)
        elif state == "WARNING":
            color = (0,255,255)
        else:
            color = (0,0,255)

        cv2.rectangle(frame, tl, br, color, 3)
        now = time.time()
        dt = now - prev_time
        prev_time = now
        fps = 0.9*fps + 0.1*(1/dt) if fps>0 else 1/dt
        flash_timer += dt
        show_flash = (flash_timer % 1.0) < 0.5

        cv2.putText(frame, f"STATE: {state}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        if state == "DANGER":
            if show_flash:
                cv2.putText(frame, "DANGER DANGER", (140,240), cv2.FONT_HERSHEY_DUPLEX, 1.8, (0,0,255), 5)

        cv2.imshow("Hand-Gun Danger Detector", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

main()
