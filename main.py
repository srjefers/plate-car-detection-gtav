import cv2
import numpy as np
import mss
import time
from ultralytics import YOLO

def main():
    CONF_THRESHOLD = 0.5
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

            for box in model_frame[0].boxes:
                class_id = int(box.cls.item())
                if box.conf.item() < CONF_THRESHOLD:
                    continue

                if class_id not in [2, 3, 5, 7]:
                    continue
                
                print(f"box.xyxy.cpu().numpy() --+ {box.xyxy.cpu().numpy()}")
                print(f"box.conf.item() --+ {box.conf.item()}")
                
                name = model.names[class_id]
                print(f"cls --+ {class_id} es un {name}")


            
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
