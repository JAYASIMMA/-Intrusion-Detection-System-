import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# Configuration
SENDER_EMAIL = "yourname@gmail.com"
APP_PASSWORD = "your-16-char-app-password"
RECEIVER_EMAIL = "recipient@example.com"

# Create the email
msg = MIMEMultipart()
msg['From'] = SENDER_EMAIL
msg['To'] = RECEIVER_EMAIL
msg['Subject'] = "Python Email Test"

body = "This email was sent from a Python script in 2025!"
msg.attach(MIMEText(body, 'plain'))

try:
    # Connect to Gmail's SMTP server
    server = smtplib.SMTP('smtp.gmail.com', 587)
    server.starttls()  # Secure the connection
    server.login(SENDER_EMAIL, APP_PASSWORD)
    
    # Send the email
    server.send_message(msg)
    print("Email sent successfully!")
    
    server.quit()
except Exception as e:
    print(f"Error: {e}")
