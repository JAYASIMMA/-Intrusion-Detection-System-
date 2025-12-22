import os
import cv2
import numpy as np
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from datetime import datetime, timedelta
from flask import Flask, render_template, request, redirect, url_for, flash, session, current_app, jsonify, Response
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from threading import Thread, Lock
import time
import pickle
from sqlalchemy import select
from webcam_streamer import WebcamStreamer
# Initialize Flask App
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///intruder_detection.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Initialize Database
db = SQLAlchemy(app)

# Initialize Login Manager
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/intruder_images', exist_ok=True)
os.makedirs('static/models', exist_ok=True)
os.makedirs('static/img', exist_ok=True)

# Create a placeholder image for camera preview
placeholder_image_path = os.path.join('static', 'img', 'no-camera-preview.jpg')
if not os.path.exists(placeholder_image_path):
    # Create a simple black image as placeholder
    placeholder_img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.imwrite(placeholder_image_path, placeholder_img)

# Training lock to prevent concurrent training
training_lock = Lock()
training_in_progress = False

# Global variables for detection system
detection_system = None
detection_running = False

# Global variables for streaming system
streamer = None
streamer_running = False

# Check if OpenCV face module is available
try:
    from cv2.face import LBPHFaceRecognizer_create
    FACE_RECOGNITION_AVAILABLE = True
    print("OpenCV face recognition module is available")
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    print("Warning: OpenCV face recognition module not available. Please install opencv-contrib-python.")

# Email Configuration
EMAIL_ADDRESS = "your_email@gmail.com"
EMAIL_PASSWORD = "your_app_password"
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# Telegram Configuration
TELEGRAM_BOT_TOKEN = "YOUR_BOT_TOKEN_HERE"  # Replace with your actual token
TELEGRAM_CHAT_ID = "YOUR_CHAT_ID_HERE"      # Replace with your actual chat ID

# Database Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    face_encoding = db.Column(db.PickleType, nullable=True)
    trained = db.Column(db.Boolean, default=False)
    notification_email = db.Column(db.String(100), nullable=True)
    notification_phone = db.Column(db.String(20), nullable=True)

class IntruderLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    image_path = db.Column(db.String(200), nullable=False)
    notified = db.Column(db.Boolean, default=False)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# Helper Functions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def send_email_notification(user, image_path):
    try:
        msg = MIMEMultipart()
        msg['From'] = EMAIL_ADDRESS
        msg['To'] = user.notification_email or user.email
        msg['Subject'] = "Intruder Alert Detected!"
        
        body = f"""
        <html>
        <body>
            <h2 style="color:#e74c3c;">Intruder Alert!</h2>
            <p>An unknown person has been detected in your monitored area.</p>
            <p><strong>User:</strong> {user.name}</p>
            <p><strong>Time:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p>Please see the attached image for details.</p>
            <p>Regards,<br>Intruder Detection System</p>
        </body>
        </html>
        """
        
        msg.attach(MIMEText(body, 'html'))
        
        with open(image_path, 'rb') as f:
            img_data = f.read()
        image = MIMEImage(img_data, name=os.path.basename(image_path))
        msg.attach(image)
        
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
        
        return True
    except Exception as e:
        print(f"Email sending failed: {e}")
        return False

def send_sms_notification(user):
    # This is a placeholder for SMS functionality
    # In a real implementation, you would use services like Twilio
    print(f"SMS would be sent to {user.notification_phone}: Intruder detected for user {user.name}")
    return True

def train_single_user(user_id):
    """Train a single user with their uploaded images"""
    with app.app_context():
        print(f"Training user {user_id}")
        user = db.session.get(User, user_id)
        if not user:
            print(f"User {user_id} not found")
            return False
        
        # Load all images for this user
        user_images = []
        user_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(user_id))
        print(f"User directory: {user_dir}")
        
        if not os.path.exists(user_dir):
            print(f"User directory {user_dir} does not exist")
            return False
        
        image_files = [f for f in os.listdir(user_dir) if allowed_file(f)]
        if not image_files:
            print(f"No images found for user {user_id}")
            return False
        
        print(f"Found {len(image_files)} images for user {user_id}")
        
        for filename in image_files:
            img_path = os.path.join(user_dir, filename)
            print(f"Processing image: {img_path}")
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                # Resize image for consistent training
                img = cv2.resize(img, (100, 100))
                user_images.append(img)
            else:
                print(f"Failed to read image: {img_path}")
        
        if not user_images:
            print("No valid images found for training")
            return False
        
        try:
            # Create a user-specific model
            recognizer = LBPHFaceRecognizer_create()
            labels = [0] * len(user_images)  # All images belong to this user (label 0)
            recognizer.train(user_images, np.array(labels))
            
            # Save the trained model
            model_path = os.path.join('static', 'models', f'user_{user_id}_model.xml')
            print(f"Saving model to {model_path}")
            recognizer.write(model_path)
            
            # Verify model was saved
            if os.path.exists(model_path):
                print(f"Model successfully saved to {model_path}")
            else:
                print(f"Failed to save model to {model_path}")
                return False
            
            # Mark user as trained
            user.trained = True
            db.session.commit()
            print(f"User {user_id} marked as trained")
            
            return True
        except Exception as e:
            print(f"Error during training: {e}")
            return False

def train_multi_user_model():
    """Train a multi-user model with all trained users"""
    global training_in_progress
    
    with training_lock:
        if training_in_progress:
            print("Training already in progress")
            return False
        
        training_in_progress = True
        
        try:
            with app.app_context():
                print("Starting multi-user face recognition training")
                
                # Get all trained users
                trained_users = db.session.execute(select(User).where(User.trained == True)).scalars().all()
                if not trained_users:
                    print("No trained users found")
                    training_in_progress = False
                    return False
                
                # Prepare training data
                faces = []
                labels = []
                label_map = {}  # Maps user IDs to integer labels
                
                for idx, user in enumerate(trained_users):
                    user_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(user.id))
                    if not os.path.exists(user_dir):
                        print(f"User directory {user_dir} does not exist")
                        continue
                    
                    label_map[idx] = user.id
                    
                    image_files = [f for f in os.listdir(user_dir) if allowed_file(f)]
                    if not image_files:
                        print(f"No images found for user {user.id}")
                        continue
                    
                    for filename in image_files:
                        img_path = os.path.join(user_dir, filename)
                        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            # Resize image for consistent training
                            img = cv2.resize(img, (100, 100))
                            faces.append(img)
                            labels.append(idx)
                
                if not faces:
                    print("No faces found for training")
                    training_in_progress = False
                    return False
                
                print(f"Training with {len(faces)} faces from {len(trained_users)} users")
                
                # Train the recognizer
                recognizer = LBPHFaceRecognizer_create()
                recognizer.train(faces, np.array(labels))
                
                # Save the trained model and label map
                model_path = os.path.join('static', 'models', 'multi_user_model.xml')
                print(f"Saving multi-user model to {model_path}")
                recognizer.write(model_path)
                
                # Verify model was saved
                if not os.path.exists(model_path):
                    print(f"Failed to save multi-user model to {model_path}")
                    training_in_progress = False
                    return False
                
                label_map_path = os.path.join('static', 'models', 'label_map.pkl')
                with open(label_map_path, 'wb') as f:
                    pickle.dump(label_map, f)
                
                print("Multi-user face recognition model trained successfully")
                training_in_progress = False
                return True
        except Exception as e:
            print(f"Error during training: {e}")
            training_in_progress = False
            return False

# Routes
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        remember = True if request.form.get('remember') else False
        
        user = db.session.execute(select(User).where(User.email == email)).scalar_one_or_none()
        
        if not user or not check_password_hash(user.password, password):
            flash('Please check your login details and try again.', 'danger')
            return redirect(url_for('login'))
        
        login_user(user, remember=remember)
        return redirect(url_for('dashboard'))
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        notification_email = request.form.get('notification_email')
        notification_phone = request.form.get('notification_phone')
        
        user = db.session.execute(select(User).where(User.email == email)).scalar_one_or_none()
        
        if user:
            flash('Email address already exists.', 'danger')
            return redirect(url_for('register'))
        
        new_user = User(
            name=name,
            email=email,
            password=generate_password_hash(password, method='pbkdf2:sha256'),
            notification_email=notification_email,
            notification_phone=notification_phone
        )
        
        db.session.add(new_user)
        db.session.commit()
        
        # Create user directory for uploads
        user_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(new_user.id))
        os.makedirs(user_dir, exist_ok=True)
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

@app.route('/dashboard')
@login_required
def dashboard():
    # Count trained users
    trained_users_count = db.session.execute(select(User).where(User.trained == True)).scalar()
    
    # Count recent alerts (last 7 days)
    week_ago = datetime.now() - timedelta(days=7)
    recent_alerts_count = db.session.execute(
        select(IntruderLog).where(
            IntruderLog.user_id == current_user.id,
            IntruderLog.timestamp >= week_ago
        )
    ).scalar()
    
    # Count false positives (you would need to add a field to track this)
    false_positive_count = 0  # Placeholder
    
    return render_template('dashboard.html', 
                          user=current_user, 
                          trained_users_count=trained_users_count,
                          recent_alerts_count=recent_alerts_count,
                          false_positive_count=false_positive_count)

@app.route('/train', methods=['GET', 'POST'])
@login_required
def train():
    if request.method == 'POST':
        if 'file' not in request.files:
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({'error': 'No file part'}), 400
            flash('No file part', 'danger')
            return redirect(request.url)
        
        files = request.files.getlist('file')
        if not files or files[0].filename == '':
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({'error': 'No selected file'}), 400
            flash('No selected file', 'danger')
            return redirect(request.url)
        
        # Check if face recognition is available
        if not FACE_RECOGNITION_AVAILABLE:
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({'error': 'Face recognition module not available. Please install opencv-contrib-python.'}), 400
            flash('Face recognition module not available. Please install opencv-contrib-python.', 'danger')
            return redirect(request.url)
        
        user_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(current_user.id))
        os.makedirs(user_dir, exist_ok=True)
        
        uploaded_files = []
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                file_path = os.path.join(user_dir, filename)
                file.save(file_path)
                uploaded_files.append(filename)
        
        if not uploaded_files:
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({'error': 'No valid images uploaded'}), 400
            flash('No valid images uploaded', 'danger')
            return redirect(request.url)
        
        print(f"Uploaded {len(uploaded_files)} files for user {current_user.id}")
        
        # Train the single user model first
        Thread(target=train_single_user, args=(current_user.id,)).start()
        
        # Then train the multi-user model
        Thread(target=train_multi_user_model).start()
        
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'success': True, 'message': 'Training started'})
        flash('Images uploaded and training started! Please wait a moment before starting detection.', 'success')
        return redirect(url_for('train'))
    
    # Get list of user's uploaded images
    user_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(current_user.id))
    user_images = []
    
    if os.path.exists(user_dir):
        for filename in os.listdir(user_dir):
            if allowed_file(filename):
                user_images.append(filename)
    
    # Check if model exists
    model_path = os.path.join('static', 'models', 'multi_user_model.xml')
    model_exists = os.path.exists(model_path)
    
    # Get all trained users
    trained_users = db.session.execute(select(User).where(User.trained == True)).scalars().all()
    
    return render_template('train.html', user=current_user, user_images=user_images, 
                          model_exists=model_exists, face_recognition_available=FACE_RECOGNITION_AVAILABLE,
                          trained_users=trained_users)

@app.route('/check_training_status')
def check_training_status():
    model_path = os.path.join('static', 'models', 'multi_user_model.xml')
    if os.path.exists(model_path) and not training_in_progress:
        return jsonify({'status': 'complete'})
    else:
        return jsonify({'status': 'training'})

@app.route('/detect')
@login_required
def detect():
    # Check if face recognition is available
    if not FACE_RECOGNITION_AVAILABLE:
        flash('Face recognition module not available. Please install opencv-contrib-python.', 'danger')
        return redirect(url_for('train'))
    
    # Check if the model file exists
    model_path = os.path.join('static', 'models', 'multi_user_model.xml')
    if not os.path.exists(model_path):
        flash('Please train your face first before starting detection.', 'warning')
        return redirect(url_for('train'))
    
    # Import the webcam detection system
    from webcam_detection import WebcamIntruderDetection
    
    global detection_system, detection_running
    
    if not detection_system:
        detection_system = WebcamIntruderDetection(app)
    
    # Check available cameras before starting
    available_cameras = detection_system.check_available_cameras()
    if not available_cameras:
        flash('No cameras found. Please check your camera connection.', 'danger')
        return redirect(url_for('dashboard'))
    
    if detection_system.start():
        detection_running = True
        flash(f'Webcam intruder detection started! Using camera {detection_system.camera_index}. Press "q" in the detection window to stop.', 'info')
    else:
        flash('Detection is already running.', 'warning')
    
    return redirect(url_for('dashboard'))

@app.route('/detect_page')
@login_required
def detect_page():
    # Check if face recognition is available
    if not FACE_RECOGNITION_AVAILABLE:
        flash('Face recognition module not available. Please install opencv-contrib-python.', 'danger')
        return redirect(url_for('train'))
    
    # Check if the model file exists
    model_path = os.path.join('static', 'models', 'multi_user_model.xml')
    if not os.path.exists(model_path):
        flash('Please train your face first before starting detection.', 'warning')
        return redirect(url_for('train'))
    
    return render_template('detect_page.html')

@app.route('/video_feed')
@login_required
def video_feed():
    """Video streaming route"""
    global streamer, streamer_running
    
    if not streamer or not streamer_running:
        return "Camera not started", 404
    
    return Response(streamer.generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/history')
@login_required
def history():
    intruder_logs = db.session.execute(
        select(IntruderLog).where(IntruderLog.user_id == current_user.id).order_by(IntruderLog.timestamp.desc())
    ).scalars().all()
    return render_template('history.html', logs=intruder_logs)

@app.route('/manage_users')
@login_required
def manage_users():
    trained_users = db.session.execute(select(User).where(User.trained == True)).scalars().all()
    return render_template('manage_users.html', trained_users=trained_users)

# API Routes for Dashboard
@app.route('/api/detection_status')
def detection_status():
    """API endpoint to check if detection is running"""
    global detection_running
    return jsonify({'running': detection_running})

@app.route('/api/start_detection', methods=['POST'])
def api_start_detection():
    """API endpoint to start detection"""
    try:
        global detection_system, detection_running
        
        if not detection_system:
            from webcam_detection import WebcamIntruderDetection
            detection_system = WebcamIntruderDetection(app)
        
        # Check available cameras before starting
        available_cameras = detection_system.check_available_cameras()
        if not available_cameras:
            return jsonify({'success': False, 'message': 'No cameras found. Please check your camera connection.'})
        
        if detection_system.start():
            detection_running = True
            return jsonify({'success': True, 'message': f'Detection started successfully using camera {detection_system.camera_index}'})
        else:
            return jsonify({'success': False, 'message': 'Detection is already running'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/stop_detection', methods=['POST'])
def api_stop_detection():
    """API endpoint to stop detection"""
    try:
        global detection_system, detection_running
        
        if detection_system and detection_system.stop():
            detection_running = False
            return jsonify({'success': True, 'message': 'Detection stopped successfully'})
        else:
            return jsonify({'success': False, 'message': 'Detection is not running'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

# API Routes for Camera Streamer
@app.route('/api/start_streamer', methods=['POST'])
@login_required
def api_start_streamer():
    """API endpoint to start the camera streamer"""
    global streamer, streamer_running
    
    try:
        if not streamer:
            from webcam_streamer import WebcamStreamer
            streamer = WebcamStreamer(app)
        
        # Check available cameras before starting
        available_cameras = streamer.check_available_cameras()
        if not available_cameras:
            return jsonify({'success': False, 'message': 'No cameras found. Please check your camera connection.'})
        
        if streamer.start():
            streamer_running = True
            return jsonify({'success': True, 'message': f'Camera started successfully using camera {streamer.camera_index}'})
        else:
            return jsonify({'success': False, 'message': 'Camera is already running'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/stop_streamer', methods=['POST'])
@login_required
def api_stop_streamer():
    """API endpoint to stop the camera streamer"""
    global streamer, streamer_running
    
    try:
        if streamer and streamer.stop():
            streamer_running = False
            return jsonify({'success': True, 'message': 'Camera stopped successfully'})
        else:
            return jsonify({'success': False, 'message': 'Camera is not running'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

# Create database tables
with app.app_context():
    db.create_all()

if __name__ == '__main__':
    app.run(debug=True)