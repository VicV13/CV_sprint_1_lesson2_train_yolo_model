import yaml
import cv2
import os
import random
import matplotlib.pyplot as plt

def verify_and_visualize(data_yaml_path: str):
    try:
        with open(data_yaml_path, 'r', encoding='utf-8') as f:
            data_config = yaml.safe_load(f)
    except FileNotFoundError:
        return

    class_names = data_config.get('names')
    train_images_rel_path = data_config.get('train')
    dataset_root_path_rel = data_config.get('path')

    yaml_dir = os.path.dirname(data_yaml_path)
    dataset_root_abs_path = os.path.abspath(os.path.join(yaml_dir, dataset_root_path_rel))
    train_images_abs_path = os.path.abspath(os.path.join(dataset_root_abs_path, train_images_rel_path))
    
    train_labels_abs_path = train_images_abs_path.replace('images', 'labels')

    all_images = [f for f in os.listdir(train_images_abs_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
    if not all_images:
        return
        
    random_image_name = random.choice(all_images)
    image_path = os.path.join(train_images_abs_path, random_image_name)

    label_name = os.path.splitext(random_image_name)[0] + '.txt'
    label_path = os.path.join(train_labels_abs_path, label_name)

    image = cv2.imread(image_path)
    img_height, img_width, _ = image.shape
    
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                
                class_id = int(parts[0])
                x_center, y_center, width, height = map(float, parts[1:])
                
                box_w = int(width * img_width)
                box_h = int(height * img_height)
                x_min = int((x_center * img_width) - box_w / 2)
                y_min = int((y_center * img_height) - box_h / 2)
                
                class_name = class_names[class_id]
                cv2.rectangle(image, (x_min, y_min), (x_min + box_w, y_min + box_h), (0, 255, 0), 2)
                cv2.putText(image, class_name, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(f"Верификация разметки: {random_image_name}")
    plt.axis('off')
    plt.show()

if __name__ == '__main__':
    path_to_my_yaml = 'config/data.yaml' 
    verify_and_visualize(path_to_my_yaml)