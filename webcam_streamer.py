# webcam_streamer.py
import cv2
import numpy as np
import time
import threading
import pickle
import os
from datetime import datetime
from flask import Response, current_app
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

class WebcamStreamer:
    def __init__(self, app):
        self.app = app
        self.camera_index = 0
        self.cap = None
        self.running = False
        self.thread = None
        self.last_notification_time = 0
        self.notification_cooldown = 30  # seconds between notifications
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.recognizer = None
        self.keras_model = None
        self.label_map = {}
        self.model_path = 'face_recognition_model_augmented.keras'
        # self.model_path = os.path.join('static', 'models', 'multi_user_model.xml') # Legacy path
        self.label_map_path = os.path.join('static', 'models', 'label_map.pkl')
        self.frame = None
        self.lock = threading.Lock()
        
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
        """Load the Keras face recognition model"""
        if os.path.exists(self.model_path):
            try:
                print(f"Loading Keras model from {self.model_path}...")
                self.keras_model = load_model(self.model_path)
                print("Keras model loaded successfully")
                return True
            except Exception as e:
                print(f"Error loading Keras model: {e}")
                return False
        else:
            print(f"Model file not found: {self.model_path}")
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
        """Start the camera capture in a separate thread"""
        if self.running:
            return False
        
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            print(f"Failed to open camera {self.camera_index}")
            return False
        
        self.running = True
        self.thread = threading.Thread(target=self.capture_frames)
        self.thread.daemon = True
        self.thread.start()
        
        print(f"Camera started on index {self.camera_index}")
        return True
    
    def stop(self):
        """Stop the camera capture"""
        if not self.running:
            return False
        
        self.running = False
        
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        
        if self.cap:
            self.cap.release()
        
        print("Camera stopped")
        return True
    
    def capture_frames(self):
        """Capture frames from the camera"""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to read frame")
                break
            
            # Process the frame
            processed_frame = self.process_frame(frame)
            
            # Store the frame with thread safety
            with self.lock:
                self.frame = processed_frame.copy()
            
            # Small delay to reduce CPU usage
            time.sleep(0.03)
        
        # Clean up
        self.running = False
        if self.cap:
            self.cap.release()
        print("Frame capture ended")
    
    def process_frame(self, frame):
        """Process a frame for face detection and recognition"""
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces in the frame
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            # Draw rectangle around the face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Extract the face ROI
            face_roi = gray[y:y+h, x:x+w]
            
            # Resize to match Keras model input size (assuming 224x224)
            face_roi_resized = cv2.resize(face_roi, (224, 224))
            
            user_name = "Unknown"
            confidence = 0
            is_intruder = False
            
            # Use Keras model for prediction
            if self.keras_model:
                try:
                    # Preprocess for Keras
                    roi_array = img_to_array(face_roi_resized)
                    roi_array = np.expand_dims(roi_array, axis=0)
                    roi_array = roi_array / 255.0  # Normalize

                    predictions = self.keras_model.predict(roi_array, verbose=0)
                    max_index = np.argmax(predictions[0])
                    confidence = predictions[0][max_index] * 100
                    
                    # Map index to user name (0->gates, 1->jack, 2->modi)
                    mapped_id = max_index + 1 
                    if mapped_id in self.text_labels:
                        user_name = self.text_labels[mapped_id]
                    else:
                        user_name = f"Class {max_index}"
                        
                    # If confidence is low, consider as intruder
                    if confidence < 60:
                        is_intruder = True
                        
                except Exception as e:
                    print(f"Prediction error: {e}")
                    user_name = "Error"
            else:
                 user_name = "No Model"

            if is_intruder:
                current_time = time.time()
                
                # Check cooldown period
                if current_time - self.last_notification_time > self.notification_cooldown:
                    # Save intruder image
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    img_path = os.path.join('static', 'intruder_images', f'intruder_{timestamp}.jpg')
                    cv2.imwrite(img_path, frame)
                    
                    # Log the intruder detection
                    with self.app.app_context():
                        from app import db, User, IntruderLog, send_email_notification, send_sms_notification
                        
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

                        # Send Telegram Notification
                        from app import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
                        from telegram_utils import send_telegram_alert
                        send_telegram_alert(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, 
                                            f"Intruder Detected! Unknown person detected at {timestamp}", 
                                            img_path)
                        
                        # Send other notifications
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
                    
                    self.last_notification_time = current_time
                
                # Add label for intruder
                cv2.putText(frame, "INTRUDER", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            else:
                # Add label for recognized user or status
                if self.keras_model:
                     cv2.putText(frame, f"{user_name} ({int(confidence)}%)", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                else:
                     cv2.putText(frame, "Face", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        return frame
    
    def get_frame(self):
        """Get the current frame"""
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
        return None
    
    def generate_frames(self):
        """Generate frames for streaming"""
        while self.running:
            frame = self.get_frame()
            if frame is not None:
                # Encode the frame as JPEG
                ret, jpeg = cv2.imencode('.jpg', frame)
                if ret:
                    # Convert to bytes
                    frame_bytes = jpeg.tobytes()
                    
                    # Yield the frame in multipart format
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')
            
            # Small delay to reduce CPU usage
            time.sleep(0.03)
    
    def get_current_frame(self):
        """Get the current frame as a JPEG image"""
        frame = self.get_frame()
        if frame is not None:
            ret, jpeg = cv2.imencode('.jpg', frame)
            if ret:
                return jpeg.tobytes()
        return None