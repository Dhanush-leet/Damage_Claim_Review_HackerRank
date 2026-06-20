import os
import csv
from PIL import Image, ImageDraw

def generate_mock_image(file_path: str, bg_color: str, text: str, draw_damage_func=None):
    """
    Generates a synthetic JPG image with a colored background, text, and optional custom drawings.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    img = Image.new("RGB", (640, 480), color=bg_color)
    draw = ImageDraw.Draw(img)
    
    # Draw simple outline representing the object
    draw.rectangle([50, 50, 590, 430], outline="white", width=3)
    
    # Run custom drawing function if provided (e.g. cracks, dents)
    if draw_damage_func:
        draw_damage_func(draw)
        
    # Draw label text
    draw.text((20, 20), text, fill="white")
    
    img.save(file_path, "JPEG")

def draw_cracks(draw):
    # Laptop screen cracks
    draw.line([100, 100, 300, 350], fill="red", width=3)
    draw.line([300, 350, 500, 200], fill="red", width=3)
    draw.line([250, 250, 400, 400], fill="red", width=2)
    # Write damage text
    draw.text((320, 360), "CRACK", fill="red")

def draw_dent(draw):
    # Car body dent
    draw.ellipse([200, 180, 400, 320], outline="red", width=4)
    draw.line([200, 180, 400, 320], fill="red", width=2)
    draw.line([400, 180, 200, 320], fill="red", width=2)
    draw.text((280, 240), "DENT", fill="red")

def draw_crushed_box(draw):
    # Crushed package lines
    draw.line([60, 60, 200, 200], fill="red", width=4)
    draw.line([580, 60, 440, 200], fill="red", width=4)
    draw.rectangle([150, 150, 490, 350], outline="red", width=3)
    draw.text((260, 240), "CRUSHED / OPEN", fill="red")

def create_all_mock_data(data_dir: str = "data"):
    """
    Creates mock datasets and synthetic images in the specified directory.
    """
    images_dir = os.path.join(data_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    # 1. Create Mock Images
    mock_images = {
        "laptop_crack_1.jpg": ("#2b2b2b", "VLM TEST: LAPTOP SCREEN CRACK", draw_cracks),
        "car_dent_1.jpg": ("#1c3b57", "VLM TEST: CAR FRONT DOOR DENT", draw_dent),
        "package_damaged_1.jpg": ("#6e4a24", "VLM TEST: DELIVERED BOX CRUSHED", draw_crushed_box),
        "laptop_clean_1.jpg": ("#2b2b2b", "VLM TEST: LAPTOP NO DAMAGE", None),
        "car_clean_1.jpg": ("#1c3b57", "VLM TEST: BLUE SEDAN DOOR", None),
        "blurry_bumper_1.jpg": ("#4d4d4d", "VLM TEST: BLURRY LOW QUALITY BUMPER", None),
        "dog_image_1.jpg": ("#3c6e47", "VLM TEST: ANIMAL DOG (MISMATCH)", None)
    }
    
    for filename, (color, label, draw_func) in mock_images.items():
        img_path = os.path.join(images_dir, filename)
        if not os.path.exists(img_path):
            generate_mock_image(img_path, color, label, draw_func)
            
    # 2. Create user_history.csv
    history_file = os.path.join(data_dir, "user_history.csv")
    if not os.path.exists(history_file):
        with open(history_file, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["user_id", "past_claims_count", "flagged_claims_count", "account_risk_score"])
            writer.writerows([
                ["user_john", 1, 0, 0.05],
                ["user_mary", 0, 0, 0.00],
                ["user_scammer", 8, 5, 0.90],
                ["user_clara", 2, 0, 0.10],
                ["user_steve", 1, 1, 0.50]
            ])
            
    # 3. Create train.csv
    train_file = os.path.join(data_dir, "train.csv")
    if not os.path.exists(train_file):
        with open(train_file, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # Writing extra columns to represent typical competition features and labels
            writer.writerow([
                "id", "user_id", "chat_history", "image_names", 
                "label_object_type", "label_verdict", "label_severity"
            ])
            writer.writerows([
                [
                    "claim_1001", "user_john", 
                    "User: I dropped my laptop yesterday. The screen has huge cracks across it. Agent: Oh no! Please send a photo. User: I have attached the screen photo.",
                    "laptop_crack_1.jpg", "laptop", "SUPPORTED", "HIGH"
                ],
                [
                    "claim_1002", "user_mary",
                    "User: Someone dented my car door in the parking lot. The front door has a big circular dent. Agent: Can you upload an image? User: Uploaded it, here you go.",
                    "car_dent_1.jpg", "car", "SUPPORTED", "MEDIUM"
                ],
                [
                    "claim_1003", "user_scammer",
                    "User: The package was crushed during shipping. The contents are completely broken. Agent: Let me inspect the box. User: Sending a snapshot of the box.",
                    "package_damaged_1.jpg", "package", "SUPPORTED", "HIGH"
                ],
                [
                    "claim_1004", "user_clara",
                    "User: My laptop screen has cracks all over. Agent: Please send a picture. User: Here is the picture of my cracked screen.",
                    "laptop_clean_1.jpg", "laptop", "CONTRADICTED", "NONE"
                ],
                [
                    "claim_1005", "user_steve",
                    "User: The bumper of my car is scratched. Agent: Please upload a clear photo of the bumper. User: Sure, here it is.",
                    "blurry_bumper_1.jpg", "car", "INSUFFICIENT", "NONE"
                ]
            ])
            
    # 4. Create test.csv
    test_file = os.path.join(data_dir, "test.csv")
    if not os.path.exists(test_file):
        with open(test_file, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # In test, we do not have the labels, and we might have slightly different header names
            writer.writerow(["claim_id", "userid", "conversation", "images"])
            writer.writerows([
                [
                    "claim_test_2001", "user_john",
                    "User: My laptop screen is shattered. Agent: Send photo. User: Here it is.",
                    "laptop_crack_1.jpg"
                ],
                [
                    "claim_test_2002", "user_mary",
                    "User: There is a dent in my car front door. Agent: Please show me. User: Here is the image.",
                    "car_dent_1.jpg"
                ],
                [
                    "claim_test_2003", "user_scammer",
                    "User: My package is smashed. Agent: Show photos. User: Sending photos now.",
                    "package_damaged_1.jpg"
                ],
                [
                    "claim_test_2004", "user_clara",
                    "User: My laptop keyboard has missing keys. Agent: Upload picture of the keyboard. User: Ok.",
                    "laptop_clean_1.jpg"
                ],
                [
                    "claim_test_2005", "user_steve",
                    "User: The bumper is deeply gouged. Agent: Send photo. User: Here it is.",
                    "blurry_bumper_1.jpg"
                ],
                [
                    "claim_test_2006", "user_john",
                    "User: My laptop screen is cracked. Agent: Send photo. User: Here.",
                    "dog_image_1.jpg"  # Object mismatch
                ]
            ])

if __name__ == "__main__":
    create_all_mock_data("data")
    print("Mock datasets and images generated successfully.")
