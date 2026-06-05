# api/main.py
# API FastAPI pour SenSante - Assistant pré-diagnostic médical

from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv
from groq import Groq

# --- Schémas Pydantic ---

class PatientInput(BaseModel):
    """Données d'entrée : les symptômes d'un patient."""
    
    age: int = Field(
        ..., ge=0, le=120, 
        description="Âge en années"
    )
    sexe: str = Field(
        ..., 
        description="Sexe : M ou F"
    )
    temperature: float = Field(
        ..., ge=35.0, le=42.0, 
        description="Température en Celsius"
    )
    tension_sys: int = Field(
        ..., ge=60, le=250, 
        description="Tension systolique"
    )
    toux: bool = Field(
        ..., 
        description="Présence de toux"
    )
    fatigue: bool = Field(
        ..., 
        description="Présence de fatigue"
    )
    maux_tete: bool = Field(
        ..., 
        description="Présence de maux de tête"
    )
    region: str = Field(
        ..., 
        description="Région du Sénégal"
    )


class DiagnosticOutput(BaseModel):
    """Données de sortie : le résultat du diagnostic."""
    
    diagnostic: str = Field(
        ..., 
        description="Diagnostic prédit"
    )
    probabilite: float = Field(
        ..., 
        description="Probabilité du diagnostic"
    )
    confiance: str = Field(
        ..., 
        description="Niveau de confiance"
    )
    message: str = Field(
        ..., 
        description="Recommandation"
    )
# Créer l'application
app = FastAPI(
    title="SenSante API",
    description="Assistant pré-diagnostic médical pour le Sénégal",
    version="0.2.0"
)

# Autoriser les requêtes depuis le frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En dev : tout accepter
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Route de base : vérifier que l'API fonctionne
@app.get("/health")
def health_check():
    """Vérification de l'état de l'API."""
    return {
        "status": "ok",
        "message": "SenSante API is running"
    }


# --- Charger le modèle et les encodeurs au démarrage ---
print("Chargement du modèle...")

model = joblib.load("models/model.pkl")
le_sexe = joblib.load("models/encoder_sexe.pkl")
le_region = joblib.load("models/encoder_region.pkl")
feature_cols = joblib.load("models/feature_cols.pkl")

print(f"Modèle chargé : {type(model).__name__}")
print(f"Classes : {list(model.classes_)}")

# --- Ajouter la route /predict ---
@app.post("/predict", response_model=DiagnosticOutput)
def predict(patient: PatientInput):
    """
    Prédire un diagnostic à partir des symptômes d'un patient.
    Reçoit les symptômes en JSON, renvoie le diagnostic,
    la probabilité et une recommandation.
    """

    # 1. Encoder les variables catégoriques
    try:
        sexe_enc = le_sexe.transform([patient.sexe])[0]
    except ValueError:
        return DiagnosticOutput(
            diagnostic="erreur",
            probabilite=0.0,
            confiance="aucune",
            message=f"Sexe invalide : {patient.sexe}. Utiliser M ou F."
        )

    try:
        region_enc = le_region.transform([patient.region])[0]
    except ValueError:
        return DiagnosticOutput(
            diagnostic="erreur",
            probabilite=0.0,
            confiance="aucune",
            message=f"Région inconnue : {patient.region}"
        )

    # 2. Construire le vecteur de features
    features = np.array([[
        patient.age,
        sexe_enc,
        patient.temperature,
        patient.tension_sys,
        int(patient.toux),
        int(patient.fatigue),
        int(patient.maux_tete),
        region_enc
    ]])

    # 3. Prédire
    diagnostic = model.predict(features)[0]
    probas = model.predict_proba(features)[0]
    proba_max = float(probas.max())

    # 4. Déterminer le niveau de confiance
    if proba_max >= 0.7:
        confiance = "haute"
    elif proba_max >= 0.4:
        confiance = "moyenne"
    else:
        confiance = "faible"

    # 5. Générer la recommandation
    messages = {
        "palu": "Suspicion de paludisme. Consultez un médecin rapidement.",
        "grippe": "Suspicion de grippe. Repos et hydratation recommandés.",
        "typh": "Suspicion de typhoïde. Consultation médicale nécessaire.",
        "sain": "Pas de pathologie détectée. Continuez à surveiller."
    }

    # 6. Renvoyer le résultat
    return DiagnosticOutput(
        diagnostic=diagnostic,
        probabilite=round(proba_max, 2),
        confiance=confiance,
        message=messages.get(diagnostic, "Consultez un médecin.")
    )

@app.get("/model-info")
def get_model_info():
    """Renvoie les informations sur le modèle."""
    return {
        "type du modele": type(model).__name__,
        "Classes": list(model.classes_),
        "Nombre de features": model.n_features_in_,
        "Nombre d'arbres": model.n_estimators
    }

# Charger les variables d'environnement 
load_dotenv()

# Client Groq (charge au demarrage)
groq_client = None
groq_api_key = os.getenv("GROQ_API_KEY")
if groq_api_key :
    groq_client = Groq(api_key = groq_api_key)
    print("Client groq initialise .")
else:
    print("ATTENTION: GROQ_API_KEY non trouvee." "/explain sera desactive . ")


# Ajouter le schéma Pydantic pour /explain

class ExplainInput(BaseModel):
    diagnostic: str = Field(...,
        description="Diagnostic predit par le modele")
    probabilite: float = Field(...,
        description="Probabilte du diagnostic")
    age: int = Field(...)
    sexe: str = Field(...)
    temperature: float = Field(...)
    region: str = Field(...)

class ExplainOutput(BaseModel):
    explication: str = Field(...,
        description="Explication en français")
    model_llm: str = Field(
        default="llama-3.1-8b-instant",
        description="Modele LLM utilise"
    )    

# Ajouter la route POST /explain
SYSTEM_PROMPT = """Tu es un assistant medical senegalais.
Tu reçois un diagnostic et des donnees patient.
Explique le resultat en wolof simple,
comme un medecin parlerait a son patient.
Sois rassurant mais recommande toujours
une consultation medicale.
Maximum 3 phrases.
Ne fais JAMAIS de diagnostic toi-meme.
Tu expliques uniquement le diagnostic fourni."""


@app.post("/explain",response_model=ExplainOutput)
def explain(data: ExplainInput):
    """Expliquer un diagnostic en francais avec un LLM."""
    if not groq_client:
        return ExplainOutput(
            explication="Service d'explication indisponible."
                        "Cle API non configuree",
            modele_llm="aucun"
        )
    #Construire le user prompt
    user_prompt = (
        f"Patient : {data.sexe},{data.age} ans,"
        f"region{data.region}\n"
        f"Temperature : {data.temperature} C\n"
        f"Diagnostic du modele : {data.diagnostic}"
        f"(probabilite {data.probabilite: .0%}) \n"
        f"Explique ce resultat au patient."
    )

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content":SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            max_tokens=200,
            #temperature=0.0
            #temperature=0.5
            temperature=1.0
        )
        explication = response.choices[0].message.content
    except Exception as e :
        explication = (
            f"Erreur lors de l'appel au LLM : {str(e)}"
        )
    return ExplainOutput(explication=explication)
