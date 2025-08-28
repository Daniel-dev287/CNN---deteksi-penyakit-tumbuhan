# ini kode buat testing model path yang udah simpan 
# sebenernya bisa langsung di deteksi_penyakit_daun_dengan_CNN.ipynb, cuman ini versi cpu nya biar lebih ringan aja
# kalau kua gapapa =) 

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Menggunakan device:", device)

model = models.resnet18(pretrained=True)
for i, (name, param) in enumerate(model.named_parameters()):
    if i < 30:
        param.requires_grad = False
    else:
        param.requires_grad = True

num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 15)
)

model.load_state_dict(torch.load('checkpoints/model.pth', map_location=device))
model.eval()
model.to(device)

print("Model berhasil dimuat!")
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

label_map = {
    "Pepper__bell___Bacterial_spot": "Pepper Bell - Bacterial Spot",
    "Pepper__bell___healthy": "Pepper Bell - Daun Sehat",
    "Potato___Early_blight": "Potato - Early Blight",
    "Potato___Late_blight": "Potato - Late Blight",
    "Potato___healthy": "Potato - Daun Sehat",
    "Tomato_Bacterial_spot": "Tomato - Bacterial Spot",
    "Tomato_Early_blight": "Tomato - Early Blight",
    "Tomato_Late_blight": "Tomato - Late Blight",
    "Tomato_Leaf_Mold": "Tomato - Leaf Mold",
    "Tomato_Septoria_leaf_spot": "Tomato - Septoria Leaf Spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato - Spider Mites",
    "Tomato__Target_Spot": "Tomato - Target Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato - Yellow Leaf Curl Virus",
    "Tomato__Tomato_mosaic_virus": "Tomato - Mosaic Virus",
    "Tomato_healthy": "Tomato - Daun Sehat"
}

class_names = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy"
]

def predict_image(image_path, model, transform, class_names, label_map):
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
        
    predicted_class = class_names[predicted_idx.item()]
    confidence_percent = confidence.item() * 100
    clean_label = label_map.get(predicted_class, predicted_class)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(image)
    plt.axis('off')
    plt.title(f"Prediksi: {clean_label}\nTingkat Kepercayaan: {confidence_percent:.2f}%", 
            fontsize=14, pad=20)
    plt.show()
    
    top3_probs, top3_indices = torch.topk(probabilities, 3)
    print("\nTop-3 Predictions:")
    for i in range(3):
        class_name = class_names[top3_indices[0][i].item()]
        clean_name = label_map.get(class_name, class_name)
        probability = top3_probs[0][i].item() * 100
        print(f"  {i+1}. {clean_name}: {probability:.2f}%")
    
    return clean_label, confidence_percent

try:
    test_image_path = "contoh.jpeg"
    label, confidence = predict_image(test_image_path, model, transform, class_names, label_map)
    print(f"\nHasil prediksi akhir: {label}")
    print(f"Tingkat kepercayaan: {confidence:.2f}%")
except FileNotFoundError:
    print("File gambar tidak ditemukan.")
    print("Pastikan file 'test_image.jpg' ada di direktori yang sama atau ganti path dengan benar.")

def test_multiple_images(image_paths, model, transform, class_names, label_map):
    results = []
    for path in image_paths:
        try:
            label, confidence = predict_image(path, model, transform, class_names, label_map)
            results.append((path, label, confidence))
        except Exception as e:
            print(f"Error processing {path}: {e}")
            results.append((path, "Error", 0))
    
    return results