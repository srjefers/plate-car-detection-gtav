import cv2
import numpy as np
import mss
import time
from ultralytics import YOLO

def main():
    print("Hello from gtav-cv!")
    model = YOLO("yolo11n.pt")
    with mss.mss() as sct:
        # monitor = sct.monitors[1]
        monitor = {"top": 100, "left": 100, "width": 800, "height": 600}
        time_init = time.time()
        fps_cnt = 0
        while True:
            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)
            

            model_frame = model(frame[:, :, :3], verbose=False)
            
            # cv2.imshow("frame",frame)
            cv2.imshow("frame",model_frame[0].plot())
            key = cv2.waitKey(1)
            if time.time() - time_init >= 1.0:
                print(fps_cnt)
                time_init = time.time()
                fps_cnt = 0
            fps_cnt += 1
            
            if key & 0xFF == ord('q'):
                break

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
