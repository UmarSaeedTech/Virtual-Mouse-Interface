import cv2
from cvzone.HandTrackingModule import HandDetector
import pyautogui
import numpy as np

# 1. Performance Settings
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False # Required so hitting the corners doesn't crash the program

cap = cv2.VideoCapture(0)
cam_w, cam_h = 640, 480
cap.set(3, cam_w)
cap.set(4, cam_h)

screen_w, screen_h = pyautogui.size()
detector = HandDetector(detectionCon=0.8, maxHands=1)

sm_val = 5 
plocX, plocY = 0, 0
clocX, clocY = 0, 0

# 2. DYNAMIC MOUSEPAD CALIBRATION
# We use different padding for X and Y to perfectly match your Mac's rectangular screen
frame_r_x = 100  # Left/Right padding
frame_r_y = 120  # Top/Bottom padding

is_clicked = False

print(f"Umar AI: Full-Screen Optimization Active ({screen_w}x{screen_h}).")

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    hands, img = detector.findHands(img, flipType=False)

    # Draw the calibrated mousepad
    cv2.rectangle(img, (frame_r_x, frame_r_y), (cam_w - frame_r_x, cam_h - frame_r_y), (255, 0, 255), 2)

    if hands:
        lmList = hands[0]['lmList']
        x1, y1 = lmList[8][0:2]  # Index Tip
        x2, y2 = lmList[12][0:2] # Middle Tip
        
        fingers = detector.fingersUp(hands[0])

        # ==========================================
        # MODE 1: MOVE (Index UP, Middle DOWN)
        # ==========================================
        if fingers[1] == 1 and fingers[2] == 0:
            # Map coordinates using the specific X and Y paddings
            x_map = np.interp(x1, (frame_r_x, cam_w - frame_r_x), (0, screen_w))
            y_map = np.interp(y1, (frame_r_y, cam_h - frame_r_y), (0, screen_h))

            # Apply smooth filter
            clocX = plocX + (x_map - plocX) / sm_val
            clocY = plocY + (y_map - plocY) / sm_val

            # 3. THE CLAMP FIX: Forces the cursor to stay exactly inside the screen bounds
            # This guarantees you can touch the extreme top, bottom, left, and right edges!
            safe_x = max(0, min(screen_w - 1, clocX))
            safe_y = max(0, min(screen_h - 1, clocY))

            pyautogui.moveTo(safe_x, safe_y)
            plocX, plocY = clocX, clocY
            
            is_clicked = False 

        # ==========================================
        # MODE 2: CLICK (Index UP, Middle UP)
        # ==========================================
        elif fingers[1] == 1 and fingers[2] == 1:
            length, info, img = detector.findDistance((x1, y1), (x2, y2), img)
            
            if length < 40:
                if not is_clicked:
                    pyautogui.click()
                    is_clicked = True 
                    cv2.circle(img, (info[4], info[5]), 15, (0, 255, 0), cv2.FILLED)
                    print("Click at edge successful!")
            else:
                is_clicked = False

    cv2.imshow("Umar AI - Virtual Mouse", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()