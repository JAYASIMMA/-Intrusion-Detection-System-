# camera_test.py
import cv2

def test_cameras():
    """Test all available cameras"""
    print("Testing available cameras...")
    
    for i in range(3):  # Test cameras 0, 1, 2
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"Camera {i} is working")
                cv2.imshow(f"Camera {i} Test", frame)
                cv2.waitKey(3000)  # Show for 3 seconds
                cv2.destroyWindow(f"Camera {i} Test")
            else:
                print(f"Camera {i} opened but cannot read frame")
            cap.release()
        else:
            print(f"Camera {i} cannot be opened")
    
    cv2.destroyAllWindows()
    print("Camera test completed")

if __name__ == "__main__":
    test_cameras()