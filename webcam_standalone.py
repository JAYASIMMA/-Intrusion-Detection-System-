# webcam_standalone.py
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from webcam_detection import WebcamIntruderDetection

if __name__ == "__main__":
    # Create a minimal Flask app context for database operations
    from flask import Flask
    app = Flask(__name__)
    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///intruder_detection.db'
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    
    # Initialize the detection system
    detection_system = WebcamIntruderDetection(app)
    
    # Start detection
    if detection_system.start():
        print("Webcam detection started. Press 'q' to quit.")
        try:
            # Keep the main thread alive
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("Stopping detection...")
            detection_system.stop()
    else:
        print("Failed to start detection")