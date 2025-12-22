import requests
import os

def send_telegram_alert(token, chat_id, message, image_path=None):
    """
    Send a message and optional image to a Telegram chat.
    """
    if not token or not chat_id:
        print("Telegram token or chat ID not configured.")
        return False

    try:
        # Send text message
        url_msg = f"https://api.telegram.org/bot{token}/sendMessage"
        data_msg = {"chat_id": chat_id, "text": message}
        requests.post(url_msg, data=data_msg)

        # Send image if provided
        if image_path and os.path.exists(image_path):
            url_photo = f"https://api.telegram.org/bot{token}/sendPhoto"
            with open(image_path, "rb") as f:
                files = {"photo": f}
                data_photo = {"chat_id": chat_id, "caption": "Intruder Detected Snapshot"}
                requests.post(url_photo, data=data_photo, files=files)
        
        print("Telegram notification sent successfully.")
        return True
    except Exception as e:
        print(f"Failed to send Telegram notification: {e}")
        return False
