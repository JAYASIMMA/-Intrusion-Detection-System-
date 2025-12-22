# webcam_detection.py
import os
import cv2
import numpy as np
import time
import threading
import pickle
from datetime import datetime
from flask import current_app

class WebcamIntruderDetection:
    def __init__(self, app):
        self.app = app
        self.camera_index = 0  # Default camera
        self.cap = None
        self.running = False
        self.thread = None
        self.last_notification_time = 0
        self.notification_cooldown = 30  # seconds between notifications
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.recognizer = None
        self.label_map = {}
        self.model_path = os.path.join('static', 'models', 'multi_user_model.xml')
        self.label_map_path = os.path.join('static', 'models', 'label_map.pkl')
        
        # Load the model and label map if they exist
        self.load_model()
        self.text_labels = self.load_labels_from_text()

    def load_labels_from_text(self):
        """Load labels from label.txt as fallback"""
        label_file = 'label.txt'
        file_map = {}
        if os.path.exists(label_file):
            print(f"Loading labels from {label_file}")
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split(':')
                    if len(parts) >= 2:
                        try:
                            # format "1: gates"
                            uid = int(parts[0].strip())
                            name = parts[1].strip()
                            file_map[uid] = name
                        except Exception as e:
                            print(f"Error parsing line in label.txt: {e}")
        return file_map
    
    def load_model(self):
        """Load the trained face recognition model and label map"""
        if os.path.exists(self.model_path) and os.path.exists(self.label_map_path):
            try:
                from cv2.face import LBPHFaceRecognizer_create
                self.recognizer = LBPHFaceRecognizer_create()
                self.recognizer.read(self.model_path)
                
                with open(self.label_map_path, 'rb') as f:
                    self.label_map = pickle.load(f)
                
                print("Face recognition model loaded successfully")
                return True
            except Exception as e:
                print(f"Error loading model: {e}")
                return False
        else:
            print("Model or label map not found")
            return False
    
    def check_available_cameras(self):
        """Check for available cameras"""
        available_cameras = []
        for i in range(10):  # Check first 10 camera indices
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                available_cameras.append(i)
                cap.release()
        
        if available_cameras:
            print(f"Available cameras: {available_cameras}")
            self.camera_index = available_cameras[0]  # Use the first available camera
            return available_cameras
        else:
            print("No cameras found")
            return []
    
    def start(self):
        """Start the detection process in a separate thread"""
        if self.running:
            return False
        
        if not self.load_model():
            print("Failed to load model")
            return False
        
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            print(f"Failed to open camera {self.camera_index}")
            return False
        
        self.running = True
        self.thread = threading.Thread(target=self.detect_intruders)
        self.thread.daemon = True
        self.thread.start()
        
        print(f"Detection started on camera {self.camera_index}")
        return True
    
    def stop(self):
        """Stop the detection process"""
        if not self.running:
            return False
        
        self.running = False
        
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        
        if self.cap:
            self.cap.release()
        
        cv2.destroyAllWindows()
        print("Detection stopped")
        return True
    
    def detect_intruders(self):
        """Main detection loop"""
        print("Starting detection loop")
        
        # Create a new Flask app context for this thread
        with self.app.app_context():
            # Import the required modules here to avoid circular imports
            # Import the required modules here to avoid circular imports
            from app import db, User, IntruderLog, send_email_notification, send_sms_notification, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
            from telegram_utils import send_telegram_alert
            
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame")
                    break
                
                # Convert to grayscale for face detection
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Detect faces in the frame
                faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
                
                for (x, y, w, h) in faces:
                    # Draw rectangle around the face
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    
                    # Extract the face ROI
                    face_roi = gray[y:y+h, x:x+w]
                    
                    # Resize to match training size
                    face_roi = cv2.resize(face_roi, (100, 100))
                    
                    # Predict the face
                    if self.recognizer:
                        label, confidence = self.recognizer.predict(face_roi)
                        
                        # Get user name from label map
                        user_name = "Unknown"
                        if label in self.label_map:
                            user_id = self.label_map[label]
                            user = db.session.get(User, user_id)
                            if user:
                                user_name = user.name
                            elif user_id in self.text_labels:
                                user_name = self.text_labels[user_id]
                        
                        # If confidence is high, it's likely an unknown person (intruder)
                        if confidence > 70:  # Threshold for unknown faces
                            current_time = time.time()
                            
                            # Check cooldown period
                            if current_time - self.last_notification_time > self.notification_cooldown:
                                # Save intruder image
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                img_path = os.path.join('static', 'intruder_images', f'intruder_{timestamp}.jpg')
                                cv2.imwrite(img_path, frame)
                                
                                # Create log entry for all users
                                trained_users = db.session.execute(db.select(User).where(User.trained == True)).scalars().all()
                                for user in trained_users:
                                    intruder_log = IntruderLog(
                                        user_id=user.id,
                                        image_path=img_path,
                                        notified=False
                                    )
                                    db.session.add(intruder_log)
                                
                                db.session.commit()
                                
                                # Send notifications to all users
                                for user in trained_users:
                                    if user.notification_email:
                                        send_email_notification(user, img_path)
                                    if user.notification_phone:
                                        send_sms_notification(user)
                                    
                                    # Mark log as notified
                                    for log in user.intruder_logs:
                                        if log.image_path == img_path and not log.notified:
                                            log.notified = True
                                
                                db.session.commit()

                                # Send Telegram Notification
                                send_telegram_alert(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, 
                                                    f"Intruder Detected! Unknown person detected at {timestamp}", 
                                                    img_path)
                                
                                self.last_notification_time = current_time
                            
                            # Add label for intruder
                            cv2.putText(frame, "INTRUDER", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                        else:
                            # Add label for recognized user
                            cv2.putText(frame, user_name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    else:
                        # If no recognizer, just show "Face"
                        cv2.putText(frame, "Face", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                # Display the frame
                cv2.imshow('Intruder Detection', frame)
                
                # Exit on 'q' key press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # Clean up
            self.running = False
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()
            print("Detection loop ended")