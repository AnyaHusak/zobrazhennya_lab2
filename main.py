import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
import cv2
from skimage.restoration import denoise_tv_chambolle
from scipy.ndimage import rotate

print("Завантаження даних MNIST...")
mnist = tf.keras.datasets.mnist
(X_train_full, y_train_full), (X_test, y_test) = mnist.load_data()
X_train_full, X_test = X_train_full / 255.0, X_test / 255.0

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.15, random_state=42
)

# побудова CNN
model = models.Sequential([
    layers.Reshape((28, 28, 1), input_shape=(28, 28)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("\nПочаток навчання моделі...")
history = model.fit(X_train, y_train, epochs=5, validation_data=(X_val, y_val))

def prepare_image_rof(image_path):
    """Функція для підготовки фото до формату MNIST з використанням ROF."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Не вдалося знайти зображення за шляхом: {image_path}")

    img_float = img / 255.0
    denoised = denoise_tv_chambolle(img_float, weight=0.15)
    
    # інверсія
    denoised_uint8 = (denoised * 255).astype(np.uint8)
    _, thresh = cv2.threshold(denoised_uint8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        margin = max(w, h) // 4
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(thresh.shape[1] - x, w + 2 * margin)
        h = min(thresh.shape[0] - y, h + 2 * margin)
        
        cropped = thresh[y:y+h, x:x+w]
    else:
        cropped = thresh

    resized = cv2.resize(cropped, (28, 28), interpolation=cv2.INTER_AREA)
    
    return resized / 255.0

def recognize_with_rotation(model, image):
    """Функція обертає зображення на різні кути та обирає найімовірнішу цифру."""
    best_prob = 0
    best_digit = -1
    best_angle = 0
    best_image = None
    
    angles = range(-45, 46, 15)
    
    print("\nПроцес розпізнавання під різними кутами:")
    for angle in angles:
        rotated = rotate(image, angle, reshape=False, order=1, mode='constant', cval=0.0)
        tensor_img = rotated.reshape(1, 28, 28, 1)
        
        # передбачення
        prediction = model.predict(tensor_img, verbose=0)
        prob = np.max(prediction)
        digit = np.argmax(prediction)
        
        print(f"Кут: {angle:3d}° | Розпізнано як: {digit} | Впевненість: {prob*100:.2f}%")
        
        if prob > best_prob:
            best_prob = prob
            best_digit = digit
            best_angle = angle
            best_image = rotated
            
    return best_digit, best_prob, best_angle, best_image

print("\n" + "="*50)
print("РОЗПІЗНАВАННЯ ФОТОГРАФІЙ")
print("="*50)

while True:
    user_input = input("\nВведіть назву файлу з цифрою (наприклад, 1.jpg) або 'q' для виходу: ")
    
    if user_input.lower() in ['q', 'й', 'exit', 'quit']:
        print("Роботу завершено.")
        break
        
    my_photo_path = user_input.strip()
    
    if os.path.exists(my_photo_path):
        print(f"\nОбробка фотографії: {my_photo_path}...")
        
        try:
            prepared_img = prepare_image_rof(my_photo_path)
            digit, prob, angle, final_img = recognize_with_rotation(model, prepared_img)
            
            print(f"\n--- РЕЗУЛЬТАТ ДЛЯ {my_photo_path} ---")
            print(f"Найкращий варіант: Цифра {digit}")
            print(f"Впевненість моделі: {prob*100:.2f}%")
            print(f"Оптимальний кут повороту: {angle}°")
            plt.figure(figsize=(8, 4))
            plt.subplot(1, 2, 1)
            plt.title(f"Підготовлене фото (ROF)")
            plt.imshow(prepared_img, cmap='gray')
            plt.subplot(1, 2, 2)
            plt.title(f"Розпізнано: {digit}\n(Кут: {angle}°)")
            plt.imshow(final_img, cmap='gray')
            plt.show()
            
        except Exception as e:
            print(f"[ПОМИЛКА] Під час обробки виникла проблема: {e}")
    else:
        print(f"[УВАГА] Файл '{my_photo_path}' не знайдено.")
        print("Переконайся, що файл лежить у тій самій папці, що і скрипт, та перевірте розширення (.jpg, .png тощо).")