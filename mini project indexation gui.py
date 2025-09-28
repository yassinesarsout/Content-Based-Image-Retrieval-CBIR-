import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import pandas as pd
import cv2
import os
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input # type: ignore
from tensorflow.keras.models import Model # type: ignore


base_model = VGG16(weights='imagenet')
vgg_model = Model(inputs=base_model.input, outputs=base_model.get_layer('fc1').output)

def extract_vgg16_features(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    features = vgg_model.predict(img)
    return features.flatten()

def indexer_images_vgg(chemin_repertoire):
    index = {}
    for nom_fichier in os.listdir(chemin_repertoire):
        chemin_fichier = os.path.join(chemin_repertoire, nom_fichier)
        if chemin_fichier.lower().endswith(('.jpg', '.jpeg', '.png')):
            features = extract_vgg16_features(chemin_fichier)
            index[nom_fichier] = features
    return index

def rechercher_images_similaires_vgg(image_requete_path, index, nombre_resultats=5):
    requete_features = extract_vgg16_features(image_requete_path)
    distances = []
    for nom_fichier, features in index.items():
        distance = np.linalg.norm(requete_features - features)
        distances.append((nom_fichier, distance))
    distances.sort(key=lambda x: x[1])
    return distances[:nombre_resultats]

def calculer_correlogramme(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    glcm = graycomatrix(img, distances=[5], angles=[0], levels=256, symmetric=True, normed=True)
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    return correlation

def indexer_images(chemin_repertoire):
    index = {}
    for nom_fichier in os.listdir(chemin_repertoire):
        chemin_fichier = os.path.join(chemin_repertoire, nom_fichier)
        if chemin_fichier.lower().endswith(('.png', '.jpg', '.jpeg')):
            image = cv2.imread(chemin_fichier)
            histogramme = cv2.calcHist([image], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            index[nom_fichier] = histogramme.flatten()
    return index

def indexer_images_gray(chemin_repertoire):
    index = {}
    for nom_fichier in os.listdir(chemin_repertoire):
        chemin_fichier = os.path.join(chemin_repertoire, nom_fichier)
        if chemin_fichier.lower().endswith(('.png', '.jpg', '.jpeg')):
            image = cv2.imread(chemin_fichier)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            histogramme = cv2.calcHist([image], [0], None, [256], [0, 256]).flatten()
            index[nom_fichier] = histogramme.flatten()
    return index

def indexer_images_correlogramme(chemin_repertoire):
    index_images = {}
    for nom_fichier in os.listdir(chemin_repertoire):
        if nom_fichier.lower().endswith(('.png', '.jpg', '.jpeg')):
            chemin_image = os.path.join(chemin_repertoire, nom_fichier)
            correlation = calculer_correlogramme(chemin_image)
            if correlation is not None:
                index_images[nom_fichier] = correlation
    return index_images

def rechercher_images_similaires(image_requete_path, index, nombre_resultats=5):
    image_requete = cv2.imread(image_requete_path)
    histogramme_requete = cv2.calcHist([image_requete], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten()
    distances = []
    for nom_fichier, histogramme_indexe in index.items():
        distance = np.linalg.norm(histogramme_requete - histogramme_indexe)
        distances.append((nom_fichier, distance))
    distances.sort(key=lambda x: x[1])
    return distances[:nombre_resultats]

def rechercher_images_similaires_gray(image_requete_path, index, nombre_resultats=5):
    image_requete = cv2.imread(image_requete_path)
    image_requete_gray = cv2.cvtColor(image_requete, cv2.COLOR_BGR2GRAY)
    histogramme_requete = cv2.calcHist([image_requete_gray], [0], None, [256], [0, 256]).flatten()
    distances = []
    for nom_fichier, histogramme_indexe in index.items():
        distance = np.linalg.norm(histogramme_requete - histogramme_indexe)
        distances.append((nom_fichier, distance))
    distances.sort(key=lambda x: x[1])
    return distances[:nombre_resultats]

def rechercher_images_similaires_correlogramme(image_requete_path, index, nombre_resultats=5):
    correlation_requete = calculer_correlogramme(image_requete_path)
    if correlation_requete is None:
        return []
    distances = {}
    for nom_fichier, correlation_indexe in index.items():
        distance = abs(correlation_requete - correlation_indexe)
        distances[nom_fichier] = distance
    return sorted(distances.items(), key=lambda x: x[1])[:nombre_resultats]


class ImageSearchApp:
    def __init__(self, master):
        self.master = master
        master.title("Content-Based Image Retrieval")

        self.folder_path = ''
        self.query_image_path = ''
        self.index = {}

        self.model_var = tk.StringVar(value='vgg16')

        self.create_widget()

    def create_widget(self):
        tk.Label(self.master, text="Choose Model:").pack()
        models = ['vgg16', 'graycomatrix', 'histogramme', 'corrélogramme']
        model_menu = ttk.Combobox(self.master, textvariable=self.model_var, values=models)
        model_menu.pack()

        tk.Button(self.master, text="Select Folder", command=self.select_folder).pack(pady=5)
        tk.Button(self.master, text="Select Query Image", command=self.select_query_image).pack(pady=5)
        tk.Button(self.master, text="Search Similar Images", command=self.search_similar_images).pack(pady=10)

        self.result_frame = tk.Frame(self.master)
        self.result_frame.pack()

    def select_folder(self):
        self.folder_path = filedialog.askdirectory()

    def select_query_image(self):
        self.query_image_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])

    def search_similar_images(self):
        for widget in self.result_frame.winfo_children():
            widget.destroy()

        model = self.model_var.get()
        if model == 'histogramme':
            self.index = indexer_images(self.folder_path)
            results = rechercher_images_similaires(self.query_image_path, self.index)
        elif model == 'graycomatrix':
            self.index = indexer_images_gray(self.folder_path)
            results = rechercher_images_similaires_gray(self.query_image_path, self.index)
        elif model == 'corrélogramme':
            self.index = indexer_images_correlogramme(self.folder_path)
            results = rechercher_images_similaires_correlogramme(self.query_image_path, self.index)
        elif model == 'vgg16':
            self.index = indexer_images_vgg(self.folder_path)
            results = rechercher_images_similaires_vgg(self.query_image_path, self.index)

        tk.Label(self.result_frame, text="Top Similar Images:").pack()
        for filename, distance in results:
            tk.Label(self.result_frame, text=f"{filename}: {distance:.4f}").pack()


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageSearchApp(root)
    root.mainloop()
