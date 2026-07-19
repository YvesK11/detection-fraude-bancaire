# Détection de Fraude Bancaire — App Streamlit

Application de tableau de bord et de Machine Learning pour détecter les
transactions bancaires suspectes, basée sur le jeu de données
`Bank_transaction_scenario1.csv` (5 184 transactions, colonnes : ID Clients,
Numero de compte, Identifiant operation, Type de transaction, Status
operation, Localisation, Date, Montant, Target).

---

## 1. Structure du projet à créer

Créez un dossier sur votre ordinateur avec exactement cette structure :

```
detection-fraude-bancaire/
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
└── data/
    └── Bank_transaction_scenario1.csv
```

Les fichiers `app.py`, `requirements.txt`, `.gitignore` et ce `README.md` sont
déjà prêts (fournis ci-joint). Copiez simplement votre fichier
`Bank_transaction_scenario1.csv` dans le sous-dossier `data/`.

---

## 2. Tester l'application en local (recommandé avant de déployer)

```bash
cd detection-fraude-bancaire
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

L'app s'ouvre sur `http://localhost:8501`.

---

## 3. Créer le dépôt GitHub

1. Allez sur [github.com](https://github.com) et connectez-vous.
2. Cliquez sur **New repository** (bouton vert, ou `+` en haut à droite → *New repository*).
3. Renseignez :
   - **Repository name** : `detection-fraude-bancaire`
   - **Visibility** : Public (recommandé, pour que le lien Streamlit Cloud fonctionne facilement) ou Private.
   - Ne cochez **aucune** case d'initialisation (pas de README, pas de .gitignore — vous les avez déjà).
4. Cliquez sur **Create repository**. GitHub affiche une page avec des commandes : gardez-la ouverte.

### Pousser le code depuis votre ordinateur

Dans le dossier `detection-fraude-bancaire`, exécutez :

```bash
git init
git add .
git commit -m "Première version : app Streamlit de détection de fraude"
git branch -M main
git remote add origin https://github.com/<votre-nom-utilisateur>/detection-fraude-bancaire.git
git push -u origin main
```

> Remplacez `<votre-nom-utilisateur>` par votre nom d'utilisateur GitHub.
> Si Git vous demande de vous authentifier, utilisez un **Personal Access
> Token** (Settings → Developer settings → Personal access tokens) à la
> place du mot de passe.

---

## 4. Inviter le professeur (Habibou123) comme collaborateur

1. Sur la page du dépôt GitHub, allez dans **Settings** (onglet en haut).
2. Dans le menu de gauche, cliquez sur **Collaborators**.
3. Cliquez sur **Add people**.
4. Tapez `Habibou123` et sélectionnez son compte dans la liste.
5. Cliquez sur **Add Habibou123 to this repository**.

Il recevra une invitation par email/GitHub à accepter. Une fois acceptée, il
pourra voir et cloner le dépôt (même si celui-ci est privé).

> Si le dépôt est **public**, cette étape n'est pas obligatoire pour qu'il
> puisse *voir* le code — l'ajouter en collaborateur reste utile s'il doit
> aussi pouvoir modifier ou commenter le code (issues, pull requests).

---

## 5. Déployer l'application sur Streamlit Community Cloud (gratuit)

1. Allez sur [share.streamlit.io](https://share.streamlit.io) et connectez-vous avec votre compte GitHub.
2. Cliquez sur **New app** (ou **Create app**).
3. Sélectionnez :
   - **Repository** : `<votre-nom-utilisateur>/detection-fraude-bancaire`
   - **Branch** : `main`
   - **Main file path** : `app.py`
4. Cliquez sur **Deploy**.
5. Après quelques minutes, l'app est en ligne à une adresse du type :
   `https://<votre-nom-utilisateur>-detection-fraude-bancaire.streamlit.app`

Partagez ce lien directement avec le professeur — il n'a besoin d'aucun
compte GitHub pour voir l'application tourner.

---

## 6. Récapitulatif à envoyer au professeur

Une fois les étapes 3 à 5 terminées, envoyez-lui :

- Le lien du dépôt : `https://github.com/<votre-nom-utilisateur>/detection-fraude-bancaire`
- Le lien de l'app live : `https://<votre-nom-utilisateur>-detection-fraude-bancaire.streamlit.app`
- Confirmation qu'il a bien été ajouté comme collaborateur (`Habibou123`).

---

## Contenu de l'application

- **Vue d'ensemble** : répartition Normal/Suspect, évolution dans le temps.
- **Exploration** : transactions par type, statut, localisation, montants.
- **Modèle ML** : Random Forest entraîné en direct (accuracy, précision,
  rappel, F1, matrice de confusion, importance des variables).
- **Transactions suspectes** : table filtrable + export CSV.
- Filtres interactifs dans la barre latérale (type, statut, localisation, période).
