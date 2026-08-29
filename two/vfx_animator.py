import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import sys

# ==========================================
# VFX Hand Frame Composite (MediaPipe Tasks API)
# ==========================================

def apply_glitch(frame):
    """Channel displacement and chromatic aberration effect."""
    glitch_frame = frame.copy()
    shift_r = np.random.randint(-15, 15)
    shift_g = np.random.randint(-10, 10)
    shift_b = np.random.randint(-15, 15)
    
    glitch_frame[:, :, 2] = np.roll(glitch_frame[:, :, 2], shift_r, axis=1) # R
    glitch_frame[:, :, 1] = np.roll(glitch_frame[:, :, 1], shift_g, axis=1) # G
    glitch_frame[:, :, 0] = np.roll(glitch_frame[:, :, 0], shift_b, axis=1) # B
    return glitch_frame

def apply_neon_lines(frame):
    """Edge detection with glow aesthetics."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    blurred = cv2.GaussianBlur(edges, (9, 9), 0)
    
    neon_frame = np.zeros_like(frame)
    neon_frame[:, :, 2] = blurred       # Red
    neon_frame[:, :, 0] = blurred       # Blue -> Magenta glow
    neon_frame[:, :, 1] = edges // 2    # Some green
    return neon_frame

def apply_posterize(frame):
    """Bold flat vector color blocking."""
    n_colors = 4
    indices = np.arange(0, 256)
    divider = np.linspace(0, 255, n_colors + 1, dtype=np.uint8)
    quantized = np.digitize(indices, divider) - 1
    quantized = (quantized * (255 / (n_colors - 1))).astype(np.uint8)
    return cv2.LUT(frame, quantized)

def apply_black_and_white(frame):
    """High contrast noir black and white."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=-30)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def apply_pixelate(frame, block_size=15):
    """Boxes / Pixelation effect."""
    h, w = frame.shape[:2]
    # Avoid zero dimension failure if window gets extremely glitchy
    block_size = max(1, block_size)
    vw, vh = max(1, w // block_size), max(1, h // block_size)
    small = cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

def apply_snap_invert(frame):
    """Comic Snap snapshot / Inverted colors."""
    return cv2.bitwise_not(frame)
    
def apply_thermal(frame):
    """Thermal camera heatmap effect."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def are_remaining_fingers_open(hand_landmarks):
    """Checks if the middle, ring, and pinky fingers are fully extended."""
    wrist = hand_landmarks[0]
    
    def dist(lm1, lm2):
        return (lm1.x - lm2.x)**2 + (lm1.y - lm2.y)**2 + (lm1.z - lm2.z)**2
    
    # Tips vs PIP joints for the 3 remaining fingers
    middle_open = dist(wrist, hand_landmarks[12]) > dist(wrist, hand_landmarks[10])
    ring_open   = dist(wrist, hand_landmarks[16]) > dist(wrist, hand_landmarks[14])
    pinky_open  = dist(wrist, hand_landmarks[20]) > dist(wrist, hand_landmarks[18])
    
    return middle_open and ring_open and pinky_open

def main():
    hand_model = 'hand_landmarker.task'
    face_model = 'face_landmarker.task'
    
    if not os.path.exists(hand_model) or not os.path.exists(face_model):
        print("Missing .task files for MediaPipe! They should have been downloaded.")
        sys.exit(1)

    # Prepare Hand Landmarker
    base_options_hand = python.BaseOptions(model_asset_path=hand_model)
    options_hand = vision.HandLandmarkerOptions(
        base_options=base_options_hand,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector_hand = vision.HandLandmarker.create_from_options(options_hand)

    # Prepare Face Landmarker
    base_options_face = python.BaseOptions(model_asset_path=face_model)
    options_face = vision.FaceLandmarkerOptions(
        base_options=base_options_face,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector_face = vision.FaceLandmarker.create_from_options(options_face)

    cap = cv2.VideoCapture(0)
    print("Tracking Initialized. Press ESC to stop the feed.")

    vfx_mode = 0         # Stores current VFX mode (0 through 7)
    prev_state_open = False

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break
        
        image = cv2.flip(image, 1) 
        h, w, _ = image.shape
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        # Process tracking for hands and mesh
        hand_result = detector_hand.detect(mp_image)
        face_result = detector_face.detect(mp_image)
        
        # Detect if remaining fingers are open to cycle VFX Mode
        any_open = False
        if hand_result.hand_landmarks:
            for hand_landmarks in hand_result.hand_landmarks:
                if are_remaining_fingers_open(hand_landmarks):
                    any_open = True
                    break
                    
        # State transition: toggle on gesture 'rise'
        if any_open and not prev_state_open:
            vfx_mode = (vfx_mode + 1) % 8
            print(f"Switched VFX Mode to {vfx_mode}")
        prev_state_open = any_open
        
        # ----------------------------------------------------
        # 1. 3D Face Wireframe Processing (Point Cloud)
        # ----------------------------------------------------
        face_mesh_canvas = np.zeros_like(image)
        if face_result.face_landmarks:
            for face_landmarks in face_result.face_landmarks:
                for idx, lm in enumerate(face_landmarks):
                    x, y = int(lm.x * w), int(lm.y * h)
                    # Draw a greenish grid-like dot cloud for mesh representation
                    cv2.circle(face_mesh_canvas, (x, y), 1, (0, 200, 0), -1)

        # ----------------------------------------------------
        # 2. Hand Framing (Index+Thumb tracking)
        # ----------------------------------------------------
        mask_points = []
        if hand_result.hand_landmarks and len(hand_result.hand_landmarks) == 2:
            for hand_landmarks in hand_result.hand_landmarks:
                # thumb_tip = 4, index_tip = 8
                thumb_tip = hand_landmarks[4]
                index_tip = hand_landmarks[8]
                
                mask_points.append([int(thumb_tip.x * w), int(thumb_tip.y * h)])
                mask_points.append([int(index_tip.x * w), int(index_tip.y * h)])

        final_output = image.copy()
        
        if len(mask_points) == 4:
            pts = np.array(mask_points, np.int32)
            
            # Create a rotated bounding rectangle (maintains a "rectangular crop box" even if rotated)
            rect = cv2.minAreaRect(pts)
            box = cv2.boxPoints(rect)
            box = np.int32(box)

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [box], 255)

            # Route VFX based on cycle mode
            fx_frame = image.copy()
            
            if vfx_mode == 0:
                # Cyberpunk: Glitch + Posterize + Neon + Mesh
                glitch_base = apply_glitch(image)
                posterized = apply_posterize(glitch_base)
                neon = apply_neon_lines(image)
                fx_frame = cv2.addWeighted(posterized, 0.7, neon, 0.8, 0)
                fx_frame = cv2.addWeighted(fx_frame, 1.0, face_mesh_canvas, 1.0, 0)
                
            elif vfx_mode == 1:
                # Clean Neon Matrix
                fx_frame = apply_neon_lines(image)
                
            elif vfx_mode == 2:
                # Holographic Face Wireframe on Black
                fx_frame = face_mesh_canvas
                
            elif vfx_mode == 3:
                # VHS Glitch only
                fx_frame = apply_glitch(image)
                fx_frame = apply_posterize(fx_frame)
                
            elif vfx_mode == 4:
                # Noir Black & White
                fx_frame = apply_black_and_white(image)
                
            elif vfx_mode == 5:
                # 8-bit Pixelation Boxes
                fx_frame = apply_pixelate(image, block_size=15)
                
            elif vfx_mode == 6:
                # Thanos Snap Inversion
                fx_frame = apply_snap_invert(image)
                
            elif vfx_mode == 7:
                # Thermal Heatmap Camera
                fx_frame = apply_thermal(image)

            mask_3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            final_output = np.where(mask_3 == 255, fx_frame, image)

            cv2.polylines(final_output, [box], True, (0, 255, 255), 4)

        cv2.imshow('Dynamic Matte Composite (Cyberpunk)', final_output)
        
        if cv2.waitKey(5) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
