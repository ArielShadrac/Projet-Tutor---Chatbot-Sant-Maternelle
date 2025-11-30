import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class ChatbotSanteMaternelle:
    def __init__(self, csv_path="dataset.csv"):
        print("Chargement du dataset et préparation du moteur IA...")
        self.df = pd.read_csv(csv_path, on_bad_lines='skip', encoding='utf-8').fillna("")
        
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 4),
            lowercase=True,
            strip_accents='unicode',
            stop_words=None
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['question'])
        
        self.user_data = {}
        print("Chatbot prêt ! Je suis là pour vous aider pendant votre grossesse")

    def extract_info(self, msg):
        info = {}
        # Nom
        if m := re.search(r"(je m'appelle|mon nom est|appel[le]|suis|c'est)\s+([A-Za-zÀ-ÿ]+)", msg, re.I):
            info['name'] = m.group(2).strip().capitalize()
        # Âge
        if m := re.search(r"(\d+)\s*(ans|années)", msg, re.I):
            info['age'] = int(m.group(1))
        # Semaines
        if m := re.search(r"(\d+)\s*semaines?", msg, re.I):
            info['weeks_pregnant'] = int(m.group(1))
        return info

    def find_best_answer(self, question):
        q_vec = self.vectorizer.transform([question.lower()])
        similarities = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        best_idx = similarities.argmax()
        score = similarities[best_idx]
        
        if score < 0.18:  # un peu plus tolérant
            return None, None, score
        row = self.df.iloc[best_idx]
        return row['reponse'], row.get('conseil', ''), score

    def respond(self, message):
        message = message.strip()
        if message.lower() in ['quit', 'bye', 'au revoir', 'stop', 'exit']:
            name = self.user_data.get('name', 'Madame')
            return f"\nAu revoir {name} ! Prenez soin de vous et de bébé. Revenez quand vous voulez"

        # Extraction des infos personnelles
        self.user_data.update(self.extract_info(message))
        name = self.user_data.get('name', 'Madame')
        weeks = self.user_data.get('weeks_pregnant')

        # Recherche de réponse
        answer, conseil, score = self.find_best_answer(message)

        if answer:
            resp = f"Bonjour {name} !\n\n{answer.strip()}"
            if conseil and conseil.strip():
                resp += f"\n\nConseil : {conseil.strip()}"
        else:
            resp = f"""Bonjour {name} !

        Je n'ai pas bien compris votre question, mais je peux vous aider sur :

        • Quand commencer les consultations prénatales ?
        • Quels sont les signes qui doivent m’inquiéter ?
        • Comment préparer mon sac pour la maternité ?
        • Les vaccins du bébé
        • L’alimentation pendant la grossesse
        • L’accouchement, etc.

        Posez-moi votre question clairement, je suis là pour vous !"""

        # Message personnalisé selon le trimestre
        if weeks:
            if weeks <= 12:
                resp += f"\n\nVous êtes à {weeks} semaines (1er trimestre) – c’est le moment de commencer les consultations et de prendre de l’acide folique tous les jours !"
            elif weeks <= 26:
                resp += f"\n\nVous êtes à {weeks} semaines (2ème trimestre) – profitez-en, c’est souvent la période où l’on se sent le mieux !"
            else:
                resp += f"\n\nVous êtes à {weeks} semaines (3ème trimestre) – l’arrivée de bébé approche ! Avez-vous préparé votre valise de maternité ?"

        return resp

    def start(self):
        print("="*70)
        print(" Actif & Prêt à vous accompagner")
        print("="*70)
        
        while True:
            try:
                msg = input("\nVous : ").strip()
                if not msg:
                    continue
                print(f"\nBot : {self.respond(msg)}\n")
            except KeyboardInterrupt:
                print("\n\nPrenez soin de vous et de bébé !")
                break

if __name__ == "__main__":
    bot = ChatbotSanteMaternelle("dataset.csv")
    bot.start()
