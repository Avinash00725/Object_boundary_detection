This project is a realtime computer-vision prototype that detects a user’s **hand** using only **classical CV techniques** (no MediaPipe, no OpenPose) and monitors how close the hand comes to a **virtual object** (a gun image placed at the center of the screen).

When the user’s fingertip approaches or touches the object’s virtual boundary, the system triggers a warning:

> **DANGER DANGER**

The project aims to demonstrate:
- Real-time hand detection (8–20 FPS on CPU)
- Fingertip tracking using contours + centroid heuristics
- A virtual object (gun.jpg) placed on the video feed
- Distance-based interaction classification:
  - **SAFE** – hand far from object  
  - **WARNING** – hand approaching object  
  - **DANGER** – hand touching or extremely close  

This project is built with **OpenCV + NumPy**, and runs on Linux, Windows, or macOS.

---
The system measures **distance between fingertip and object boundary** and labels:
| State     | Meaning                            | Color   |
|-----------|-------------------------------------|---------|
| SAFE      | Hand far                            | Green   |
| WARNING   | Hand near                           | Yellow  |
| DANGER    | Touching / extremely close          | Red     |

| State     | Condition |
|-----------|-----------|
| SAFE      | ratio > 0.6 |
| WARNING   | 0.3 < ratio ≤ 0.6 |
| DANGER    | ratio ≤ 0.3 **OR** distance = 0 |
