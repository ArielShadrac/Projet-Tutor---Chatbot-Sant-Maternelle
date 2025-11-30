# app.py
from flask import Flask, request, jsonify, render_template, session, redirect, url_for, flash
from pymongo import MongoClient
from datetime import datetime
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from dotenv import load_dotenv
import os

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "ton_secret_key_ultra_securise")

# === MongoDB ===
client = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017/"))
db = client['chatbot']
users = db['users']
messages = db['messages']

# === IA Chatbot ===
print("Chargement du dataset et du cerveau IA...")
df = pd.read_csv("dataset.csv", on_bad_lines='skip', encoding='utf-8').fillna("")
vectorizer = TfidfVectorizer(ngram_range=(1,4), lowercase=True, strip_accents='unicode')
tfidf_matrix = vectorizer.fit_transform(df['question'])

def extract_info(msg):
    info = {}
    if m := re.search(r"(je m'appelle|mon nom est|appel[le]|suis|c'est)\s+([A-Za-zÀ-ÿ]+)", msg, re.I):
        info['name'] = m.group(2).strip().capitalize()
    if m := re.search(r"(\d+)\s*(ans|années)", msg, re.I):
        info['age'] = int(m.group(1))
    if m := re.search(r"(\d+)\s*semaines?", msg, re.I):
        info['weeks_pregnant'] = int(m.group(1))
    return info

def get_answer(question):
    q_vec = vectorizer.transform([question.lower()])
    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
    idx = sims.argmax()
    if sims[idx] < 0.18:
        return None, None
    row = df.iloc[idx]
    return row['reponse'].strip(), row.get('conseil', '').strip()

# === ROUTES ===
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = users.find_one({"username": username, "password": password})
        if user:
            session['user_id'] = str(user['_id'])
            session['username'] = username
            return redirect('/')
        flash('Identifiants incorrects')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if users.find_one({"username": username}):
            flash('Ce nom existe déjà')
        else:
            users.insert_one({"username": username, "password": password, "created_at": datetime.now()})
            flash('Inscription réussie ! Connectez-vous')
            return redirect('/login')
    return render_template('register.html')

@app.route('/chat', methods=['POST'])
def chat():
    if 'username' not in session:
        return jsonify({"message": "Connectez-vous d'abord !"}), 401

    user_msg = request.json.get('message', '').strip()
    if not user_msg:
        return jsonify({"message": "Message vide"})

    # Extraction infos
    info = extract_info(user_msg)
    name = info.get('name', session['username'])
    weeks = info.get('weeks_pregnant')

    # IA
    answer, conseil = get_answer(user_msg)
    if answer:
        response = f"Bonjour {name} !\n\n{answer}"
        if conseil:
            response += f"\n\nConseil : {conseil}"
    else:
        response = f"""Bonjour {name} !

Je n'ai pas bien compris, mais je peux vous aider sur :
• Quand commencer les consultations prénatales ?
• Quels sont les signes d'alerte ?
• Comment préparer mon sac pour la maternité ?
• Les vaccins du bébé, l'allaitement...

Posez-moi votre question clairement"""

    if weeks:
        if weeks <= 12:
            response += f"\n\nVous êtes à {weeks} semaines (1er trimestre) – pensez à l'acide folique !"
        elif weeks <= 26:
            response += f"\n\nVous êtes à {weeks} semaines (2ème trimestre) – profitez-en !"
        else:
            response += f"\n\nVous êtes à {weeks} semaines (3ème trimestre) – l’accouchement approche !"

    # Sauvegarde
    messages.insert_one({"user": name, "text": user_msg, "type": "user", "time": datetime.now()})
    messages.insert_one({"user": "Bot", "text": response, "type": "bot", "time": datetime.now()})

    return jsonify({"message": response})

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

if __name__ == '__main__':
    print("Lancement du Chatbot Santé Maternelle – Version FINALE")
    app.run(debug=True, port=5000)