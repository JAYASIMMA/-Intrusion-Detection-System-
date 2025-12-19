# app.py
import os
import cv2
import numpy as np
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from threading import Thread
import time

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

# Create upload directory if not exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/intruder_images', exist_ok=True)

# Email Configuration (Replace with your credentials)
EMAIL_ADDRESS = "your_email@gmail.com"
EMAIL_PASSWORD = "your_app_password"
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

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
    return User.query.get(int(user_id))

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

def train_face_recognition(user_id):
    user = User.query.get(user_id)
    if not user:
        return False
    
    # Load all images for this user
    user_images = []
    user_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(user_id))
    
    if not os.path.exists(user_dir):
        return False
    
    for filename in os.listdir(user_dir):
        if allowed_file(filename):
            img_path = os.path.join(user_dir, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                user_images.append(img)
    
    if not user_images:
        return False
    
    # Simple face recognition using OpenCV's LBPH
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    labels = [user_id] * len(user_images)
    recognizer.train(user_images, np.array(labels))
    
    # Save the trained model
    model_path = os.path.join('static', 'models', f'user_{user_id}.xml')
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    recognizer.write(model_path)
    
    user.trained = True
    db.session.commit()
    return True

def detect_intruders(user_id):
    user = User.query.get(user_id)
    if not user or not user.trained:
        return
    
    model_path = os.path.join('static', 'models', f'user_{user_id}.xml')
    if not os.path.exists(model_path):
        return
    
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    cap = cv2.VideoCapture(0)
    last_notification_time = 0
    notification_cooldown = 30  # seconds
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            label, confidence = recognizer.predict(face_roi)
            
            # If confidence is low, it's likely an unknown person
            if confidence > 70:  # Threshold for unknown faces
                current_time = time.time()
                
                # Check cooldown period
                if current_time - last_notification_time > notification_cooldown:
                    # Save intruder image
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    img_path = os.path.join('static', 'intruder_images', f'intruder_{user_id}_{timestamp}.jpg')
                    cv2.imwrite(img_path, frame)
                    
                    # Log the intruder detection
                    intruder_log = IntruderLog(
                        user_id=user_id,
                        image_path=img_path,
                        notified=False
                    )
                    db.session.add(intruder_log)
                    db.session.commit()
                    
                    # Send notifications
                    if user.notification_email:
                        send_email_notification(user, img_path)
                    if user.notification_phone:
                        send_sms_notification(user)
                    
                    intruder_log.notified = True
                    db.session.commit()
                    
                    last_notification_time = current_time
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Add label
            if confidence > 70:
                cv2.putText(frame, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            else:
                cv2.putText(frame, user.name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # Display the frame
        cv2.imshow('Intruder Detection', frame)
        
        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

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
        
        user = User.query.filter_by(email=email).first()
        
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
        
        user = User.query.filter_by(email=email).first()
        
        if user:
            flash('Email address already exists.', 'danger')
            return redirect(url_for('register'))
        
        # Fixed password hashing - use pbkdf2:sha256 instead of sha256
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
    return render_template('dashboard.html', user=current_user)

@app.route('/train', methods=['GET', 'POST'])
@login_required
def train():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            user_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(current_user.id))
            file_path = os.path.join(user_dir, filename)
            file.save(file_path)
            
            # Train the model in a separate thread
            Thread(target=train_face_recognition, args=(current_user.id,)).start()
            
            flash('Image uploaded and training started!', 'success')
            return redirect(url_for('train'))
    
    # Get list of user's uploaded images
    user_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(current_user.id))
    user_images = []
    
    if os.path.exists(user_dir):
        for filename in os.listdir(user_dir):
            if allowed_file(filename):
                user_images.append(filename)
    
    return render_template('train.html', user=current_user, user_images=user_images)

@app.route('/detect')
@login_required
def detect():
    if not current_user.trained:
        flash('Please train your face first before starting detection.', 'warning')
        return redirect(url_for('train'))
    
    # Start detection in a separate thread
    Thread(target=detect_intruders, args=(current_user.id,)).start()
    
    flash('Intruder detection started! Press "q" in the detection window to stop.', 'info')
    return redirect(url_for('dashboard'))

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/history')
@login_required
def history():
    intruder_logs = IntruderLog.query.filter_by(user_id=current_user.id).order_by(IntruderLog.timestamp.desc()).all()
    return render_template('history.html', logs=intruder_logs)

# Create database tables
with app.app_context():
    db.create_all()

if __name__ == '__main__':
    app.run(debug=True)