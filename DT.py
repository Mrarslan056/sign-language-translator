import cv2
import mediapipe as mp
import numpy as np
import joblib
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# --- 1. Setup and Installation (Conceptual - run these in your terminal) ---
# pip install opencv-python mediapipe scikit-learn numpy
# (If you were using TensorFlow/Keras, you'd also install those)


# --- 2. Data Collection (Crucial and Most Time-Consuming - Explained in comments) ---
# This part is conceptual. You need to collect actual video data.
# For example, create a directory structure like:
# dataset/
# ├── A/
# │   ├── 001.mp4
# │   ├── 002.mp4
# │   └── ...
# ├── B/
# │   ├── 001.mp4
# │   └── ...
# └── Hello/
#     ├── 001.mp4
#     └── ...

# Each folder name corresponds to a sign/class label.
# Inside each folder, you'd have multiple video examples of that sign.


# --- 3. Feature Extraction (Using MediaPipe Hand Landmarks) ---
mp_hands = mp.solutions.hands
# Initialize MediaPipe Hands for feature extraction
# static_image_mode=False for video streams
# max_num_hands=2 to detect both hands
# min_detection_confidence: threshold for hand detection
hands_detector = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils # Utility for drawing landmarks

def extract_hand_landmarks(frame, hand_processor):
    """
    Extracts hand landmarks from a video frame using MediaPipe.
    Returns a flattened list of (x, y, z) coordinates for each detected hand.
    Also returns the frame with landmarks drawn for visualization.
    """
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hand_processor.process(frame_rgb) # Process the frame for hand landmarks
    
    landmarks_data = []
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            for landmark in hand_landmarks.landmark:
                # Store x, y, z coordinates. Mediapipe provides normalized coordinates.
                landmarks_data.extend([landmark.x, landmark.y, landmark.z])
            
            # Draw landmarks on the frame for visualization
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    
    # If no hands are detected, we'll return an empty list.
    # The length of landmarks_data will be 0 or 21*3 (for one hand) or 42*3 (for two hands).
    return landmarks_data, frame

# --- 4. Data Preprocessing and Feature Engineering (Implicit in data loading/generation) ---
# For this simplified example, we assume raw (x,y,z) landmarks are sufficient.
# In a real project, you'd do more: normalization, angle calculations, etc.

# --- 5. Model Training (Machine Learning/Deep Learning) ---

# Dummy data generation (for demonstration purposes if no real data is processed)
# In a real project, you would replace this with actual feature extraction from videos.
def generate_dummy_data(num_samples=200, num_landmarks_per_hand=21, num_hands=1, num_classes=5, data_dir="processed_dataset"):
    """
    Generates dummy feature data and labels for demonstration.
    Assumes a fixed number of landmarks (21) and up to two hands.
    """
    feature_dim = num_landmarks_per_hand * 3 * num_hands # 21 landmarks * (x,y,z) * number of hands
    
    X = np.random.rand(num_samples, feature_dim) # Random feature vectors
    y = np.random.randint(0, num_classes, num_samples) # Random labels (0 to num_classes-1)
    class_names = [f"Sign_{i}" for i in range(num_classes)] # Dummy class names
    
    # Save dummy data
    os.makedirs(data_dir, exist_ok=True)
    np.save(os.path.join(data_dir, 'features.npy'), X)
    np.save(os.path.join(data_dir, 'labels.npy'), y)
    with open(os.path.join(data_dir, 'class_names.json'), 'w') as f:
        json.dump(class_names, f)
    
    print(f"Dummy data generated and saved to '{data_dir}'.")
    return X, y, class_names

def load_data(data_dir="processed_dataset", min_features_expected=21*3):
    """
    Loads pre-extracted features and labels from specified directory.
    If files don't exist, generates dummy data for demonstration.
    """
    features_path = os.path.join(data_dir, 'features.npy')
    labels_path = os.path.join(data_dir, 'labels.npy')
    class_names_path = os.path.join(data_dir, 'class_names.json')

    if not os.path.exists(features_path) or not os.path.exists(labels_path) or not os.path.exists(class_names_path):
        print(f"Required data files not found in '{data_dir}'. Generating dummy data...")
        X, y, class_names = generate_dummy_data()
    else:
        print(f"Loading data from '{data_dir}'...")
        X = np.load(features_path)
        y = np.load(labels_path)
        with open(class_names_path, 'r') as f:
            class_names = json.load(f)
        print("Data loaded successfully.")
    
    # Ensure features have the expected dimension (for a single hand)
    # This check is crucial for the model's input shape
    if X.shape[1] != min_features_expected:
        print(f"Warning: Feature dimension mismatch. Expected {min_features_expected} but got {X.shape[1]}. This might cause issues.")
        # Attempt to truncate/pad if necessary, but this is a rough fix.
        # For this example, we'll assume dummy data is correct or real data is preprocessed.
        if X.shape[1] > min_features_expected:
            X = X[:, :min_features_expected] # Truncate if too many features (e.g., two hands when expecting one)
        elif X.shape[1] < min_features_expected:
            # Pad with zeros if too few features (e.g., no hand detected in some samples)
            padding = np.zeros((X.shape[0], min_features_expected - X.shape[1]))
            X = np.hstack((X, padding))

    return X, y, class_names

# --- Train the model ---
MODEL_FILENAME = 'sign_language_model.pkl'
CLASS_NAMES_FILE = 'processed_dataset/class_names.json' # Where class names are stored

def train_model():
    """Loads data, trains an SVC model, and saves it."""
    X, y, class_names = load_data()

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and train a Support Vector Classifier
    # SVC is a good starting point for classification tasks.
    # You might need to tune parameters (e.g., kernel, C, gamma) for better performance.
    model = SVC(kernel='rbf', probability=True) # probability=True to get prediction probabilities
    print("Training model...")
    model.fit(X_train, y_train)
    print("Model training complete.")

    # Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy on test set: {accuracy:.4f}")

    # Save the trained model and class names
    joblib.dump(model, MODEL_FILENAME)
    print(f"Model saved as {MODEL_FILENAME}")
    
    # Ensure class names are saved in the correct path for runtime
    os.makedirs(os.path.dirname(CLASS_NAMES_FILE), exist_ok=True)
    with open(CLASS_NAMES_FILE, 'w') as f:
        json.dump(class_names, f)
    print(f"Class names saved as {CLASS_NAMES_FILE}")

# --- 6. Real-time Recognition and Translation ---
def run_realtime_recognition():
    """
    Loads the trained model and performs real-time sign language recognition
    from a webcam feed.
    """
    
    # Load the trained model
    try:
        model = joblib.load(MODEL_FILENAME)
        print(f"Model loaded successfully from {MODEL_FILENAME}.")
    except FileNotFoundError:
        print(f"Error: Trained model '{MODEL_FILENAME}' not found. Please run the model training first.")
        print("Exiting real-time recognition.")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Exiting real-time recognition.")
        return

    # Load class names
    try:
        with open(CLASS_NAMES_FILE, 'r') as f:
            class_names = json.load(f)
        print(f"Loaded class names: {class_names}")
    except FileNotFoundError:
        print(f"Error: Class names file '{CLASS_NAMES_FILE}' not found. Ensure it was saved during training.")
        print("Exiting real-time recognition.")
        return
    except Exception as e:
        print(f"Error loading class names: {e}")
        print("Exiting real-time recognition.")
        return

    cap = cv2.VideoCapture(0) # 0 for default webcam

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    predicted_text = "Detecting..."
    # Confidence threshold for displaying predictions. Adjust based on your model's performance.
    confidence_threshold = 0.65 # Only show prediction if confidence is above this value
    
    # Expected feature length for single hand (21 landmarks * 3 coordinates)
    expected_feature_length = 21 * 3 

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Flip the frame horizontally for a mirrored view (common for webcam applications)
        frame = cv2.flip(frame, 1)

        # Extract features using MediaPipe
        features, annotated_frame = extract_hand_landmarks(frame, hands_detector)

        # Only proceed if hand landmarks are detected and match expected length
        if features and len(features) == expected_feature_length:
            try:
                # Reshape features for model prediction: [1, num_features]
                input_features = np.array(features).reshape(1, -1)
                
                # Predict probabilities for each class
                prediction_probabilities = model.predict_proba(input_features)[0]
                
                # Get the index of the class with the highest probability
                predicted_class_index = np.argmax(prediction_probabilities)
                max_confidence = prediction_probabilities[predicted_class_index]
                
                # Update predicted_text based on confidence
                if max_confidence > confidence_threshold:
                    predicted_text = class_names[predicted_class_index]
                else:
                    predicted_text = f"Uncertain ({max_confidence:.2f})"
            except Exception as e:
                predicted_text = f"Prediction Error: {e}"
                print(f"Prediction error: {e}")
        elif features and len(features) != expected_feature_length:
            predicted_text = f"Feature mismatch ({len(features)} vs {expected_feature_length})"
        else:
            predicted_text = "No hand detected"

        # Display the predicted text on the frame
        cv2.putText(annotated_frame, f"Sign: {predicted_text}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Display the confidence (optional, but useful for debugging)
        if 'max_confidence' in locals() and max_confidence > confidence_threshold:
            cv2.putText(annotated_frame, f"Confidence: {max_confidence:.2f}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('Sign Language Translator', annotated_frame)

        # Press 'q' to quit the application
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close() # Release MediaPipe resources

# --- Main execution block ---
if __name__ == "__main__":
    print("--- Sign Language to English Translator Project ---")
    print("1. Train Model (generate dummy data if none exists)")
    print("2. Run Real-time Recognition")
    print("Press 'q' at any time during recognition to quit.")

    choice = input("Enter your choice (1 or 2): ")

    if choice == '1':
        train_model()
    elif choice == '2':
        run_realtime_recognition()
    else:
        print("Invalid choice. Please enter '1' or '2'.")