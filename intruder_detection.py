# intruder_detection.py
import cv2
import numpy as np
import time
import os
import pickle
from datetime import datetime
import threading
from flask import current_app
from app import db, User, IntruderLog, send_email_notification, send_sms_notification

class IntruderDetection:
    def __init__(self, app):
        self.app = app
        self.model_path = os.path.join('static', 'models', 'multi_user_model.xml')
        self.label_map_path = os.path.join('static', 'models', 'label_map.pkl')
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.running = False
        self.notification_cooldown = 30  # seconds
        self.last_notification_time = {}
        
    def load_model(self):
        """Load the trained face recognition model and label map"""
        try:
            if not os.path.exists(self.model_path) or not os.path.exists(self.label_map_path):
                print("Model or label map not found")
                return False
            
            # Load the trained model
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(self.model_path)
            
            # Load the label map
            with open(self.label_map_path, 'rb') as f:
                self.label_map = pickle.load(f)
            
            # Create reverse label map (label -> user_id)
            self.reverse_label_map = {v: k for k, v in self.label_map.items()}
            
            # Get all users for notification
            with self.app.app_context():
                self.users = {user.id: user for user in User.query.all()}
            
            print("Model loaded successfully")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def detect_faces(self, frame):
        """Detect faces in the frame and return face coordinates"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.3, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        return faces, gray
    
    def recognize_face(self, face_roi):
        """Recognize a face using the trained model"""
        try:
            label, confidence = self.recognizer.predict(face_roi)
            user_id = self.reverse_label_map.get(label)
            user = self.users.get(user_id) if user_id else None
            return user, confidence
        except Exception as e:
            print(f"Error recognizing face: {e}")
            return None, None
    
    def handle_intruder(self, frame):
        """Handle intruder detection - save image and send notifications"""
        current_time = time.time()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save intruder image for each user
        for user_id, user in self.users.items():
            # Check cooldown period
            if user_id not in self.last_notification_time:
                self.last_notification_time[user_id] = 0
            
            if current_time - self.last_notification_time[user_id] > self.notification_cooldown:
                # Save intruder image
                img_path = os.path.join('static', 'intruder_images', f'intruder_{user_id}_{timestamp}.jpg')
                cv2.imwrite(img_path, frame)
                print(f"Intruder detected for user {user.name}! Image saved to {img_path}")
                
                # Log the intruder detection
                with self.app.app_context():
                    intruder_log = IntruderLog(
                        user_id=user_id,
                        image_path=img_path,
                        notified=False
                    )
                    db.session.add(intruder_log)
                    db.session.commit()
                    
                    # Send notifications
                    if user.notification_email:
                        if send_email_notification(user, img_path):
                            print(f"Email notification sent to {user.name}")
                        else:
                            print(f"Failed to send email notification to {user.name}")
                    
                    if user.notification_phone:
                        if send_sms_notification(user):
                            print(f"SMS notification sent to {user.name}")
                        else:
                            print(f"Failed to send SMS notification to {user.name}")
                    
                    intruder_log.notified = True
                    db.session.commit()
                
                self.last_notification_time[user_id] = current_time
    
    def draw_annotations(self, frame, faces, recognitions):
        """Draw annotations on the frame"""
        for (x, y, w, h), (user, confidence) in zip(faces, recognitions):
            # Draw rectangle around face
            if user and confidence < 70:  # Known user
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, user.name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            else:  # Unknown person
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(frame, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Add status
        status = "DETECTING" if self.running else "STOPPED"
        cv2.putText(frame, status, (frame.shape[1] - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    def run_detection(self):
        """Main detection loop"""
        if not self.load_model():
            print("Failed to load model")
            return
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Failed to open camera")
            return
        
        # Set camera resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.running = True
        print("Starting detection. Press 'q' to stop.")
        
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to capture frame")
                    break
                
                # Detect faces
                faces, gray = self.detect_faces(frame)
                
                # Recognize each face
                recognitions = []
                intruder_detected = False
                
                for (x, y, w, h) in faces:
                    face_roi = gray[y:y+h, x:x+w]
                    user, confidence = self.recognize_face(face_roi)
                    recognitions.append((user, confidence))
                    
                    # Check if it's an intruder
                    if not user or confidence >= 70:
                        intruder_detected = True
                
                # Handle intruder detection
                if intruder_detected:
                    self.handle_intruder(frame)
                
                # Draw annotations
                self.draw_annotations(frame, faces, recognitions)
                
                # Display the frame
                cv2.imshow('Intruder Detection System', frame)
                
                # Check for key press
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.running = False
                elif key == ord('s'):
                    # Save snapshot
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    snapshot_path = os.path.join('static', 'intruder_images', f'snapshot_{timestamp}.jpg')
                    cv2.imwrite(snapshot_path, frame)
                    print(f"Snapshot saved to {snapshot_path}")
                
        except KeyboardInterrupt:
            print("Detection interrupted by user")
        finally:
            # Clean up
            cap.release()
            cv2.destroyAllWindows()
            self.running = False
            print("Detection stopped")
    
    def start(self):
        """Start the detection in a separate thread"""
        if not self.running:
            self.detection_thread = threading.Thread(target=self.run_detection)
            self.detection_thread.daemon = True
            self.detection_thread.start()
            return True
        return False
    
    def stop(self):
        """Stop the detection"""
        self.running = False
        if hasattr(self, 'detection_thread'):
            self.detection_thread.join(timeout=1)
        return True