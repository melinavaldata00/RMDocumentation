import cv2
import numpy as np

# Crea immagine di test con testo
img = np.ones((200, 500, 3), dtype=np.uint8) * 255
cv2.putText(img, "Ciao OpenCV!", (50, 120),
            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)

# Converti in grigio e binarizza
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

# Trova i contorni
contours, _ = cv2.findContours(binary,
    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Disegna outline verde
result = img.copy()
cv2.drawContours(result, contours, -1, (0, 200, 80), 2)

# Salva il risultato
cv2.imwrite("risultato.png", result)
print(f"Trovati {len(contours)} contorni!")
print("Immagine salvata come risultato.png")
