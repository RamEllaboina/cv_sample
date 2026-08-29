# pyrefly: ignore [missing-import]
import cv2
# pyrefly: ignore [missing-import]
import numpy as np
import time
import math

# ==========================================
# CONFIGURATION
# ==========================================
IMAGE_PATH = "dd.jpeg"        # Path to the source image
DISPLAY_WIDTH = 550              # Width of the canvas
DISPLAY_HEIGHT = 600             # Height of the canvas
DRAW_TIME = 4.5                 # Total duration of the animation in seconds
FPS = 60                         # Target frames per second
# ==========================================

def main():
    # 1. Load the image
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        print(f"Error: Could not load image at '{IMAGE_PATH}'.")
        print("Please ensure the path is correct and the file exists.")
        return

    # Resize the image to custom dimensions
    img = cv2.resize(img, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

    # 2. Start with a completely black canvas matching the image dimensions
    canvas = np.zeros((DISPLAY_HEIGHT, DISPLAY_WIDTH, 3), dtype=np.uint8)

    # 3. Collect all pixel coordinates
    # Create grids for x and y coordinates
    xs, ys = np.meshgrid(np.arange(DISPLAY_WIDTH), np.arange(DISPLAY_HEIGHT))
    
    # Flatten and combine them into a single array of (y, x) coordinates
    coords = np.column_stack((ys.ravel(), xs.ravel()))
    
    # Shuffle the coordinates randomly to reveal pixels in random order
    np.random.shuffle(coords)

    total_pixels = len(coords)
    
    # 5. Calculate pixels_per_frame dynamically
    total_frames = int(DRAW_TIME * FPS)
    if total_frames <= 0:
        total_frames = 1
        
    pixels_per_frame = math.ceil(total_pixels / total_frames)
    target_frame_time = 1.0 / FPS

    print(f"--- Animation Info ---")
    print(f"Resolution: {DISPLAY_WIDTH}x{DISPLAY_HEIGHT}")
    print(f"Total Pixels: {total_pixels}")
    print(f"Total Frames: {total_frames}")
    print(f"Pixels per Frame: {pixels_per_frame}")
    print("----------------------")
    print("Starting animation... Press ESC to exit.")
    
    pixel_index = 0
    key = -1

    # 6. Synchronize playback using time.time()
    for _ in range(total_frames):
        frame_start = time.time()
        
        # Determine the batch of pixels to reveal on this frame
        end_index = min(pixel_index + pixels_per_frame, total_pixels)
        if pixel_index >= total_pixels:
            break
            
        batch_coords = coords[pixel_index:end_index]
        batch_ys = batch_coords[:, 0]
        batch_xs = batch_coords[:, 1]
        
        # Copy the selected pixels from the source image to the canvas
        canvas[batch_ys, batch_xs] = img[batch_ys, batch_xs]
        
        pixel_index = end_index

        # Display the frame
        cv2.imshow("Pixel Animation", canvas)

        # 7. Allow exiting anytime by pressing the ESC key
        # waitKey(1) waits for 1 ms to process GUI events
        key = cv2.waitKey(1) & 0xFF
        if key == 27: # 27 is the ASCII code for ESC
            print("\nAnimation stopped by user (ESC pressed).")
            break
            
        # Calculate time taken for this frame
        frame_time_taken = time.time() - frame_start
        
        # Sleep for the remaining time to maintain strict FPS synchronization
        time_to_wait = target_frame_time - frame_time_taken
        if time_to_wait > 0.001:  # Sleep only if there's a meaningful amount of time to wait
            time.sleep(time_to_wait)

    # 8. Show the clean final image at the end until a key is pressed
    if key != 27:
        # Just in case there are missing pixels due to math precision, fill any remaining pixels
        if pixel_index < total_pixels:
            rem_coords = coords[pixel_index:]
            canvas[rem_coords[:, 0], rem_coords[:, 1]] = img[rem_coords[:, 0], rem_coords[:, 1]]
            
        print("\nAnimation complete! Displaying final image.")
        print("Press ANY KEY to exit.")
        cv2.imshow("Pixel Animation", canvas)
        cv2.waitKey(0)

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
