import cv2
import mediapipe as mp
import math
import screen_brightness_control as sbc
import numpy as np

class BrightnessAndVolumeController:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

        # Face Detection Model
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Beauty enhancement parameters
        self.beauty_level = 50  # 0-100
        self.brightness_boost = 1.0
        self.filter_mode = 0  # 0=normal, 1=vintage, 2=warm, 3=cool
        
    def apply_beauty_enhancement(self, frame):
        """Apply advanced beauty filters"""
        # Bilateral filter for noise reduction while keeping edges sharp
        frame = cv2.bilateralFilter(frame, 15, 80, 80)
        
        # Enhance brightness slightly
        frame = cv2.convertScaleAbs(frame, alpha=self.brightness_boost, beta=15)
        
        # Apply different color filters based on mode
        if self.filter_mode == 1:  # Vintage
            # Vintage sepia effect
            kernel = np.array([[0.272, 0.534, 0.131],
                              [0.349, 0.686, 0.168],
                              [0.393, 0.769, 0.189]])
            frame = cv2.transform(frame, kernel)
        elif self.filter_mode == 2:  # Warm
            # Warm golden hour effect
            frame[:,:,0] = np.clip(frame[:,:,0] * 0.9, 0, 255)  # Blue down
            frame[:,:,2] = np.clip(frame[:,:,2] * 1.2, 0, 255)  # Red up
        elif self.filter_mode == 3:  # Cool
            # Cool blue effect
            frame[:,:,0] = np.clip(frame[:,:,0] * 1.2, 0, 255)  # Blue up
            frame[:,:,2] = np.clip(frame[:,:,2] * 0.9, 0, 255)  # Red down
            
        return frame
    
    def detect_and_enhance_face(self, frame):
        """Detect face and apply targeted enhancements"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        for (x, y, w, h) in faces:
            # Draw face rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Extract face region
            face_region = frame[y:y+h, x:x+w]
            
            # Apply skin smoothing only to face
            face_smooth = cv2.GaussianBlur(face_region, (15, 15), 0)
            face_enhanced = cv2.addWeighted(face_region, 0.6, face_smooth, 0.4, 0)
            
            # Brighten the face slightly
            face_enhanced = cv2.convertScaleAbs(face_enhanced, alpha=1.1, beta=10)
            
            # Put enhanced face back
            frame[y:y+h, x:x+w] = face_enhanced
            
            # Add beauty indicator
            cv2.putText(frame, 'Beauty Mode ON', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return len(faces) > 0

    def recognize_face(self, frame):
        """Recognize the user's face"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        face_recognized = False
        for (x, y, w, h) in faces:
            # Example logic for face recognition (add your logic here)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            face_recognized = True  # You can add specific recognition logic here
        return face_recognized

    def calculate_gesture_volume(self, landmarks, image_shape):
        """Calculate volume based on two fingers' distance"""
        # Example using middle and ring finger tips
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        h, w = image_shape[:2]
        middle_x, middle_y = int(middle_tip.x * w), int(middle_tip.y * h)
        ring_x, ring_y = int(ring_tip.x * w), int(ring_tip.y * h)
        distance = self.calculate_distance((middle_x, middle_y), (ring_x, ring_y))
        # Map distance to volume (0-100)
        volume = self.map_range(distance, 10, 150, 0, 100)
        volume = max(0, min(100, volume))
        return volume
    
    def calculate_distance(self, point1, point2):
        """Calculate distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def map_range(self, value, from_min, from_max, to_min, to_max):
        """Map value from one range to another"""
        return int(to_min + (value - from_min) * (to_max - to_min) / (from_max - from_min))
    
    def get_brightness_from_gesture(self, landmarks, image_shape):
        """Calculate brightness based on thumb and index finger distance"""
        h, w = image_shape[:2]
        
        # Get thumb tip and index finger tip coordinates
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        
        # Convert normalized coordinates to pixel coordinates
        thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
        index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)
        
        # Calculate distance between thumb and index finger
        distance = self.calculate_distance((thumb_x, thumb_y), (index_x, index_y))
        
        # Map distance to brightness (0-100)
        # Adjust these values based on your camera distance and hand size
        min_distance = 20   # Minimum distance for 0% brightness
        max_distance = 200  # Maximum distance for 100% brightness
        
        brightness = self.map_range(distance, min_distance, max_distance, 0, 100)
        brightness = max(0, min(100, brightness))  # Clamp between 0-100
        
        return brightness, (thumb_x, thumb_y), (index_x, index_y), distance
    
    def run(self):
        """Main function to run brightness control"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Camera nahi khul raha hai!")
            return
        
        print("Brightness Control shuru ho gaya!")
        print("Instructions:")
        print("- Thumb aur index finger ke beech ka distance brightness control karta hai")
        print("- Fingers paas = kam brightness, dur = zyada brightness")
        print("Controls:")
        print("  Q = Exit")
        print("  R = Reset brightness to 50%")
        print("  F = Change filter (Normal/Vintage/Warm/Cool)")
        print("  B = Adjust beauty level")
        print("  P = Adjust brightness boost")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Camera se frame nahi aa raha!")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Process the frame
                results = self.hands.process(rgb_frame)
                
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw hand landmarks
                        self.mp_drawing.draw_landmarks(

                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                        )


                        # Apply beauty enhancement
                        frame = self.apply_beauty_enhancement(frame)
                        
                        # Detect and enhance face
                        face_detected = self.detect_and_enhance_face(frame)
                        if face_detected:
                            cv2.putText(frame, 'Beauty Enhanced!', (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                        # Calculate volume from gesture
                        volume = self.calculate_gesture_volume(hand_landmarks.landmark, frame.shape)
                        # Apply system volume change (logic required)
                        # Example: sbc.set_volume(volume)
                        cv2.putText(frame, f'Volume: {volume}%', (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                        # Face blur removed - now handled in detect_and_enhance_face
                        # Get brightness from gesture
                        brightness, thumb_pos, index_pos, distance = self.get_brightness_from_gesture(
                            hand_landmarks.landmark, frame.shape
                        )
                        
                        # Set system brightness
                        try:
                            sbc.set_brightness(brightness)
                        except Exception as e:
                            print(f"Brightness set nahi ho saka: {e}")
                        
                        # Draw line between thumb and index finger
                        cv2.line(frame, thumb_pos, index_pos, (0, 255, 0), 2)
                        
                        # Draw circles on fingertips
                        cv2.circle(frame, thumb_pos, 10, (255, 0, 0), -1)
                        cv2.circle(frame, index_pos, 10, (255, 0, 0), -1)
                        
                        # Display brightness info
                        cv2.putText(frame, f'Brightness: {brightness}%', 
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        cv2.putText(frame, f'Distance: {int(distance)}px', 
                                  (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Display current filter mode
                filter_names = ['Normal', 'Vintage', 'Warm', 'Cool']
                cv2.putText(frame, f'Filter: {filter_names[self.filter_mode]} (F to change)', 
                          (10, frame.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                # Display beauty level
                cv2.putText(frame, f'Beauty: {self.beauty_level}% (B to change)', 
                          (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                # Display instructions on screen
                cv2.putText(frame, 'Q=quit, R=reset brightness, F=filter, B=beauty, P=brightness', 
                          (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)

                
                # Apply edge detection for clarity
                edges = cv2.Canny(frame, 100, 200)
                frame = cv2.bitwise_or(frame, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))

                # Soft focus filter
                soft_focus = cv2.GaussianBlur(frame, (21, 21), 0)
                frame = cv2.addWeighted(frame, 1.2, soft_focus, -0.2, 0)

                # Skin tone adjustment
                skin_tone_matrix = np.array([[1.2, 0.1, 0.0],
                                             [0.0, 1.1, 0.0],
                                             [0.0, 0.0, 1.1]])
                frame = cv2.transform(frame, skin_tone_matrix)
                
                # Adjust contrast
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                cl = clahe.apply(l)
                limg = cv2.merge((cl, a, b))
                frame = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
                
                # Show the frame
                cv2.imshow('Brightness Control - Finger Gesture', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('r') or key == ord('R'):
                    try:
                        sbc.set_brightness(50)  # Reset to 50%
                        print("Brightness reset to 50%")
                    except Exception as e:
                        print(f"Reset nahi ho saka: {e}")
                elif key == ord('f') or key == ord('F'):
                    # Cycle through filter modes
                    self.filter_mode = (self.filter_mode + 1) % 4
                    filter_names = ['Normal', 'Vintage', 'Warm', 'Cool']
                    print(f"Filter changed to: {filter_names[self.filter_mode]}")
                elif key == ord('b') or key == ord('B'):
                    # Adjust beauty level
                    self.beauty_level = (self.beauty_level + 20) % 101
                    print(f"Beauty level: {self.beauty_level}%")
                elif key == ord('p') or key == ord('P'):
                    # Adjust brightness boost
                    self.brightness_boost = 0.8 if self.brightness_boost >= 1.2 else self.brightness_boost + 0.1
                    print(f"Brightness boost: {self.brightness_boost:.1f}")
        
        except KeyboardInterrupt:
            print("\nProgram band kiya gaya.")
        
        except Exception as e:
            print(f"Error aaya: {e}")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            print("Camera aur windows band kar diye gaye.")

def check_requirements():
    """Check if all required packages are installed"""
    required_packages = ['cv2', 'mediapipe', 'screen_brightness_control']
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'mediapipe':
                import mediapipe
            elif package == 'screen_brightness_control':
                import screen_brightness_control
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("Ye packages install karne padenge:")
        for package in missing_packages:
            if package == 'cv2':
                print("pip install opencv-python")
            else:
                print(f"pip install {package}")
        return False
    return True

if __name__ == "__main__":
    if check_requirements():
        controller = BrightnessAndVolumeController()
        controller.run()
    else:
        print("\nPehle required packages install kariye, phir code run kariye!")
