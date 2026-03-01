from flask import Flask, request, jsonify
import torch
from PIL import Image
import os, random, string, time
import threading
import requests
from queue import Queue
from urllib.parse import urlparse

from resnet.datasets import test_transform
from resnet.logger import set_logger
from train import model, device

app = Flask(__name__)
logger = set_logger('./logs/logs/server.log')

request_queue: Queue = Queue()
queue_lock = threading.Lock()

IMG_SAVE_DIR = './data/web'

def is_valid_url(url):
    parsed_url = urlparse(url)
    if not (bool(parsed_url.scheme) and bool(parsed_url.netloc)):
        return False
    valid_extensions = ['.jpg', '.jpeg', '.png']
    file_extension = os.path.splitext(parsed_url.path)[1].lower()
    return file_extension in valid_extensions

def process_requests():
    while True:
        request_data = request_queue.get()
        if request_data is None:
            break
        try:
            process_image(request_data["image_path"], request_data["response"])
        except Exception as e:
            request_data["response"]["error"] = f"Error processing image: {str(e)}"
            logger.error(f"Error processing image: {str(e)}")
        finally:
            request_queue.task_done()

def process_image(image_path, response):
    image = Image.open(image_path).convert('RGB')
    image = test_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        _, predicted_class = torch.max(output, 1)
    response["prediction"] = predicted_class.item()

threading.Thread(target=process_requests, daemon=True).start()

@app.route('/')
def index():
    return jsonify({"message": "Image classification API is running."})

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'image' in request.files:
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({"error": "No selected file."}), 400
        if image_file.content_length > 5 * 1024 * 1024:
            return jsonify({"error": "File size exceeds the 5MB limit."}), 400
        try:
            timestamp = time.strftime("%Y%m%d%H%M%S", time.localtime())
            random_str = ''.join(random.choices(string.ascii_lowercase + string.digits, k=3))
            file_extension = os.path.splitext(image_file.filename)[1]
            new_filename = f"{timestamp}_{random_str}{file_extension}"
            save_path = os.path.join(IMG_SAVE_DIR, 'raw', new_filename)
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            image_file.save(save_path)
            image_path = save_path
        except Exception as e:
            return jsonify({"error": f"Error saving uploaded image: {str(e)}"}), 500
    elif 'url' in request.json:
        image_url = request.json['url']
        if not is_valid_url(image_url):
            return jsonify({"error": f"Invalid URL provided: {image_url}"}), 400
        try:
            response = requests.get(image_url)
            if response.status_code != 200:
                return jsonify({"error": f"Failed to fetch image from URL: {image_url}"}), 400
            if len(response.content) > 5 * 1024 * 1024:
                return jsonify({"error": "Remote image size exceeds the 5MB limit."}), 400
            timestamp = time.strftime("%Y%m%d%H%M%S", time.localtime())
            random_str = ''.join(random.choices(string.ascii_lowercase + string.digits, k=3))
            file_extension = os.path.splitext(image_url)[1].lower()
            image_filename = f"url_{timestamp}_{random_str}{file_extension}"
            image_path = os.path.join(IMG_SAVE_DIR, 'raw', image_filename)
            os.makedirs(os.path.dirname(image_path), exist_ok=True)
            with open(image_path, 'wb') as f:
                f.write(response.content)
        except requests.exceptions.RequestException as e:
            return jsonify({"error": f"Error downloading image from URL: {str(e)}"}), 500
    else:
        return jsonify({"error": "No image file or URL provided."}), 400
    try:
        response = {}
        process_image(image_path, response)
        return jsonify({
            "message": "Prediction complete.",
            "prediction": response["prediction"]
        })
    except Exception as e:
        return jsonify({"error": f"Error processing image: {str(e)}"}), 500

@app.route('/status', methods=['GET'])
def status():
    with queue_lock:
        queue_length = request_queue.qsize()
    return jsonify({"queue_length": queue_length})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=False)
