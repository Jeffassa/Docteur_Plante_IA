import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np
import os
import pandas as pd

# --- 1. CONFIGURATION ET STYLE DE LA PAGE ---
st.set_page_config(
    page_title="Docteur Plante",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Style personnalisé (CSS) pour améliorer l'aspect
st.markdown("""
    <style>
    .big-font {
        font-size:30px !important;
        font-weight: bold;
    }
    .stSpinner > div > div {
        color: #008000 !important; /* Vert foncé pour le spinner */
    }
    .stSuccess {
        background-color: #e0ffe0; /* Fond vert clair pour le succès */
        color: #006400; /* Texte vert foncé */
    }
    </style>
    """, unsafe_allow_html=True)


# --- 2. FONCTIONS DE CHARGEMENT ET PRÉDICTION ---

MODEL_FILENAME = 'mon_modele_plantes.h5'
CLASS_NAMES_FILE = 'class_names.txt'
TARGET_SIZE = (224, 224)
# IMPORTANT : Définir le nombre de classes (30 pour le dataset Plant Disease)
NUM_CLASSES = 30 


def load_class_names():
    """Charge les noms de classes depuis le fichier."""
    if not os.path.exists(CLASS_NAMES_FILE):
        st.error(f"Le fichier des noms de classes ({CLASS_NAMES_FILE}) est manquant.")
        return []
    with open(CLASS_NAMES_FILE, 'r') as f:
        class_names = [line.strip() for line in f]
    return class_names


@st.cache_resource
def load_model(num_classes):
    """
    Charge le modèle ML/DL en reconstruisant l'architecture pour éviter l'erreur
    "expects 1 input(s), but it received 2". 
    """
    if not os.path.exists(MODEL_FILENAME):
        st.error(f"Le modèle ({MODEL_FILENAME}) est manquant. Vérifiez votre dossier.")
        return None
    
    try:
        # 1. RECONSTRUIRE LE MODELE DE BASE (MobileNetV2)
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(*TARGET_SIZE, 3), 
            include_top=False, 
            weights='imagenet' 
        )
        base_model.trainable = False 

        # 2. RECONSTRUIRE LE MODELE SEQUENTIEL AVEC VOS COUCHES PERSONNELLES
        reconstructed_model = tf.keras.models.Sequential([
            base_model,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(num_classes, activation='softmax')
        ])

        # 3. CHARGER UNIQUEMENT LES POIDS APPRIS
        reconstructed_model.load_weights(MODEL_FILENAME)
        
        reconstructed_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        st.success("Modèle chargé et prêt pour le diagnostic !")
        return reconstructed_model
        
    except Exception as e:
        st.error(f"Erreur FATALE lors de la reconstruction/chargement du modèle : {e}")
        st.info("Veuillez vérifier que le fichier 'mon_modele_plantes.h5' est valide et que le nombre de classes (30) est correct.")
        return None


def import_and_predict(image_data, model):
    """Prépare l'image et effectue la prédiction."""
    # 1. Mise en forme de l'image
    image = ImageOps.fit(image_data, TARGET_SIZE, Image.Resampling.LANCZOS)
    image = np.asarray(image)
    image = image / 255.0  # Normalisation
    img_reshape = np.reshape(image, (1, *TARGET_SIZE, 3)) # (1, 224, 224, 3)

    # 2. Prédiction
    prediction = model.predict(img_reshape)
    return prediction


# --- 3. L'INTERFACE UTILISATEUR (STREAMLIT) ---

# Chargement du modèle et des classes
CLASS_NAMES = load_class_names()

with st.spinner('Chargement du cerveau artificiel (MobileNetV2)...'):
    # On passe le nombre de classes au chargeur de modèle
    model = load_model(NUM_CLASSES) 

if model is None or not CLASS_NAMES:
    st.stop() # Arrêter si les fichiers sont manquants

# Titre et introduction
st.markdown("<p class='big-font'>🌱 Docteur Plante : Diagnostic par Vision IA</p>", unsafe_allow_html=True)
st.markdown("---")
st.markdown(f"**Modèle :** MobileNetV2 | **Classes détectées :** {len(CLASS_NAMES)}")

# Zone de téléchargement
file = st.file_uploader("Chargez une image de feuille (JPG ou PNG)", type=["jpg", "png", "jpeg"])

# Affichage des résultats
if file is None:
    st.info("Veuillez télécharger une image pour lancer le diagnostic.")
else:
    image = Image.open(file)
    
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption='Image téléchargée', use_column_width=True)

    with col2:
        if st.button("🔬 Lancer le diagnostic IA"):
            with st.spinner('Analyse en cours...'):
                predictions = import_and_predict(image, model)
                
                # Interprétation des résultats
                predicted_class_index = np.argmax(predictions[0])
                predicted_class_name = CLASS_NAMES[predicted_class_index]
                confidence_score = 100 * np.max(predictions[0])

                # Résultat final stylisé
                st.success(f"### 🎯 Résultat : {predicted_class_name}")
                st.metric(label="Niveau de Confiance de l'IA", value=f"{confidence_score:.2f} %")
                
                st.markdown("---")
                
                # Afficher toutes les probabilités dans un graphique ou une table
                st.subheader("Distribution des 5 Premières Probabilités")
                
                # Préparer les données pour le graphique
                df_results = pd.DataFrame({
                    'Maladie': CLASS_NAMES,
                    'Probabilité': predictions[0]
                })
                
                # Tri et sélection des 5 premiers résultats
                df_chart = df_results.sort_values(by='Probabilité', ascending=False).head(5)

                # Affichage graphique (bar chart)
                st.bar_chart(df_chart.set_index('Maladie'))


# --- 4. SECTION PORTFOLIO ET INFORMATIONS ---

st.sidebar.title("📚 À Propos du Projet")
st.sidebar.markdown(
    """
    Ce projet utilise le **Deep Learning** (Transfer Learning avec MobileNetV2) pour créer un outil de diagnostic rapide en agriculture.
    
    Il est entièrement basé sur le dataset "Plant Disease" pour la détection de **30 différentes cultures/maladies**.
    """
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Développé pour un portfolio en Vision par Ordinateur.**")