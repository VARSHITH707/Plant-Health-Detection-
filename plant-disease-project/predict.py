import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import matplotlib.pyplot as plt

IMG_SIZE = 128

class_names = [
    'paddy_healthy',
    'paddy_unhealthy',
    'strawberry_healthy',
    'strawberry_unhealthy',
    'potato_healthy',
    'potato_unhealthy'
]


def load_model():

    model = keras.models.load_model("plant_disease_model.keras")
    return model


def preprocess_image(img_path):

    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    return img_array


def predict_image(model, img_path):

    img = preprocess_image(img_path)

    prediction = model.predict(img)

    class_index = np.argmax(prediction[0])
    confidence = prediction[0][class_index]

    predicted_label = class_names[class_index]

    # Split plant and health condition
    plant, health = predicted_label.split("_")

    return plant, health, confidence


def visualize_prediction(img_path, predicted_class, confidence):

    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))

    plt.imshow(img)
    plt.title(f"{predicted_class}\nConfidence: {confidence:.2f}")
    plt.axis("off")
    plt.show()


def main():

    model = load_model()

    img_path = "test_sample.jpg"   # put test image here

    if os.path.exists(img_path):
        plant, health, confidence = predict_image(model, img_path)

        print("Plant:", plant.capitalize())
        print("Health:", health.capitalize())
        print("Confidence:", round(confidence * 100, 2), "%")

        visualize_prediction(img_path, plant + "_" + health, confidence)

    else:

        print("Test image not found")


if __name__ == "__main__":
    main()