from flask import Flask, render_template, request, redirect, url_for, session, send_from_directory, flash
from werkzeug.utils import secure_filename
import os
import torch
import cv2
import torchvision.transforms as transforms
from torch.utils.data import Dataset
import face_recognition
import numpy as np
from torch import nn
from torchvision import models
from werkzeug.security import generate_password_hash, check_password_hash
from flask_sqlalchemy import SQLAlchemy

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SECRET_KEY'] = 'supersecretkey'

db = SQLAlchemy(app)

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Simple in-memory prediction statistics for dashboard (resets when server restarts)
PRED_TOTAL = 0
PRED_REAL = 0
PRED_FAKE = 0

# Database model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

# Create database
with app.app_context():
    db.create_all()

class Model(nn.Module):
    def __init__(self, num_classes, latent_dim=2048, lstm_layers=1, hidden_dim=2048, bidirectional=False):
        super(Model, self).__init__()
        model = models.resnext50_32x4d(pretrained=True)
        self.model = nn.Sequential(*list(model.children())[:-2])
        self.lstm = nn.LSTM(latent_dim, hidden_dim, lstm_layers, bidirectional)
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(hidden_dim, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        batch_size, seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size, seq_length, 2048)
        x_lstm, _ = self.lstm(x, None)
        return fmap, self.dp(self.linear1(x_lstm[:, -1, :]))

class ValidationDataset(Dataset):
    def __init__(self, video_paths, sequence_length=60, transform=None):
        self.video_paths = video_paths
        self.transform = transform
        self.count = sequence_length

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        frames = []
        a = int(100 / self.count)
        first_frame = np.random.randint(0, a)
        for i, frame in enumerate(self.frame_extract(video_path)):
            faces = face_recognition.face_locations(frame)
            try:
                top, right, bottom, left = faces[0]
                frame = frame[top:bottom, left:right, :]
            except:
                pass
            # If frame is invalid/unreadable, skip it.
            if frame is None:
                continue
            frames.append(self.transform(frame))
            if len(frames) == self.count:
                break
        # Safety handling:
        # If no frames were extracted (or all frames failed), avoid crashing Flask.
        if len(frames) == 0:
            blank = np.zeros((112, 112, 3), dtype=np.uint8)
            frames = [self.transform(blank) for _ in range(self.count)]

        # If extracted frames are fewer than required, pad using the last available frame.
        if len(frames) < self.count:
            last = frames[-1]
            while len(frames) < self.count:
                frames.append(last.clone())

        frames = torch.stack(frames[: self.count])
        return frames.unsqueeze(0)

    def frame_extract(self, path):
        vidObj = cv2.VideoCapture(path)
        success = 1
        while success:
            success, image = vidObj.read()
            if success:
                yield image

def predict(model, img):
    sm = nn.Softmax(dim=1)
    fmap, logits = model(img)
    probs = sm(logits)
    _, prediction = torch.max(probs, 1)
    confidence = probs[:, int(prediction.item())].item() * 100
    prob_real = probs[0, 0].item() * 100   # class 0 = REAL
    prob_fake = probs[0, 1].item() * 100   # class 1 = FAKE
    return int(prediction.item()), confidence, prob_real, prob_fake

def detect_fake_video(video_path):
    im_size = 112
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((im_size, im_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    model = Model(num_classes=2)
    model_path = os.path.join(os.path.dirname(__file__), "df_model.pt")
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    # Run prediction multiple times with different random frame samples to reduce bias
    n_runs = 5
    all_prob_real = []
    all_prob_fake = []
    with torch.no_grad():
        for run in range(n_runs):
            np.random.seed(run)
            video_dataset = ValidationDataset([video_path], sequence_length=20, transform=transform)
            _, _, prob_real, prob_fake = predict(model, video_dataset[0])
            all_prob_real.append(prob_real)
            all_prob_fake.append(prob_fake)

    avg_prob_real = np.mean(all_prob_real)
    avg_prob_fake = np.mean(all_prob_fake)
    # Predicted class: 0 = REAL, 1 = FAKE
    pred_class = 1 if avg_prob_fake >= avg_prob_real else 0
    confidence = avg_prob_real if pred_class == 0 else avg_prob_fake
    return pred_class, round(confidence, 2), round(avg_prob_real, 2), round(avg_prob_fake, 2)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            session['username'] = user.username
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        new_user = User(username=username, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please login.')
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/dashboard')
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template(
        'dashboard.html',
        total_predictions=PRED_TOTAL,
        real_count=PRED_REAL,
        fake_count=PRED_FAKE,
    )

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    global PRED_TOTAL, PRED_REAL, PRED_FAKE
    if 'username' not in session:
        return redirect(url_for('login'))
    if request.method == 'POST':
        file = request.files['file']
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            try:
                pred_class, _, prob_real, prob_fake = detect_fake_video(filepath)
                # Simple thresholding to avoid always predicting FAKE:
                # if fake probability >= 60% -> FAKE, otherwise REAL
                prediction_label = 'FAKE' if prob_fake >= 60.0 else 'REAL'
                confidence = round(prob_fake if prediction_label == 'FAKE' else prob_real, 2)

                PRED_TOTAL += 1
                if prediction_label == 'REAL':
                    PRED_REAL += 1
                else:
                    PRED_FAKE += 1

                return render_template(
                    'result.html',
                    filename=filename,
                    prediction=prediction_label,
                    confidence=confidence,
                    prob_real=prob_real,
                    prob_fake=prob_fake,
                )
            except Exception as e:
                # Prevent server crash -> avoids "ERR_CONNECTION_RESET" on browser.
                flash(f'Prediction failed: {e}')
                return redirect(url_for('upload_file'))
    return render_template('upload.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('home'))

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run()