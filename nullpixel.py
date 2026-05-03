import cv2
import numpy as np
import time
import os

class NullPixel:
    def __init__(self):
        # Initialize OpenCV FaceDetectorYN
        model_path = "face_detection_yunet.onnx"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file {model_path} not found.")
            
        self.detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config="",
            input_size=(320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000
        )
        
        # Initialize Background Segmenter
        seg_model_path = "selfie_segmentation.onnx"
        if not os.path.exists(seg_model_path):
            raise FileNotFoundError(f"Model file {seg_model_path} not found.")
        self.seg_net = cv2.dnn.readNet(seg_model_path)
        
        # Camera Setup
        self.cap = cv2.VideoCapture(0)
        self.pixel_size = 20
        self.pixelate = True
        self.debug = False
        self.show_hud = True
        self.remove_bg = False
        
        # UI Styling
        self.accent_color = (255, 242, 0)  # Cyan in BGR
        
    def apply_pixelation(self, img, x, y, w, h):
        """Applies a pixelation effect to a specific region of an image."""
        if w <= 0 or h <= 0:
            return img
            
        # Ensure coordinates are within frame
        img_h, img_w, _ = img.shape
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(img_w, int(x + w))
        y2 = min(img_h, int(y + h))
        
        if x2 <= x1 or y2 <= y1:
            return img

        # Get the region of interest
        roi = img[y1:y2, x1:x2]
        
        # Resize to small and back to large
        ps = max(1, self.pixel_size)
        
        # Calculate small dimensions
        roi_w = x2 - x1
        roi_h = y2 - y1
        small_w = max(1, roi_w // ps)
        small_h = max(1, roi_h // ps)
        
        # Scale down
        temp = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        
        # Scale up
        pixelated = cv2.resize(temp, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
        
        # Replace the ROI in the original image
        img[y1:y2, x1:x2] = pixelated
        return img

    def apply_background_removal(self, frame):
        """Removes background by keeping only the segmented person."""
        h, w = frame.shape[:2]
        
        # Preprocess for segmentation (256x256 is the most stable for this ONNX version)
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (256, 256), (0, 0, 0), swapRB=True, crop=False)
        self.seg_net.setInput(blob)
        
        # Inference
        mask = self.seg_net.forward()
        
        # Post-process mask
        mask = mask[0, 0] # Get first channel
        mask = cv2.resize(mask, (w, h))
        mask = cv2.merge([mask, mask, mask]) # To 3 channels
        
        # Apply mask (0.5 threshold for binary, or use raw for soft edges)
        # We'll use a soft mask for better looks
        result = (frame * mask).astype(np.uint8)
        return result

    def draw_ui(self, frame, fps, face_count=0):
        if not self.show_hud:
            return

        h, w, _ = frame.shape
        
        # Top Bar Background Overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Logo
        cv2.putText(frame, "NULLPIXEL v1.1 (YN)", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.accent_color, 2, cv2.LINE_AA)
        
        # Status Info
        status_x = w - 250
        cv2.putText(frame, f"FPS: {int(fps)}", (status_x, 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"FACES DETECTED: {face_count}", (status_x, 37), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"PIXEL DENSITY: {self.pixel_size}px", (status_x, 54), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Controls Hint (Bottom)
        cv2.rectangle(frame, (0, h-30), (w, h), (0, 0, 0), -1)
        controls_text = "[P] Pixel [B] BG [D] Debug [H] HUD [+/-] Density [ESC] Exit"
        cv2.putText(frame, controls_text, (20, h-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)

    def run(self):
        prev_time = 0
        
        print("[*] Starting NULLPIXEL with YuNet...")
        print("[*] Controls: P=Toggle Pixel, D=Toggle Debug, +/-=Density, ESC=Exit")
        
        while self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                break

            # Flip the frame horizontally for a mirror effect
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            
            # Background removal first
            if self.remove_bg:
                frame = self.apply_background_removal(frame)

            # Update detector input size if frame size changed
            self.detector.setInputSize((w, h))
            
            # Detect faces
            _, detections = self.detector.detect(frame)
            
            face_count = 0
            if detections is not None:
                face_count = len(detections)
                for det in detections:
                    # YuNet box: [x, y, w, h] are first 4 elements
                    x, y, width, height = det[:4]
                    score = det[-1]

                    if self.pixelate:
                        frame = self.apply_pixelation(frame, x, y, width, height)
                    
                    if self.debug:
                        # Draw bounding box
                        ix, iy, iw, ih = int(x), int(y), int(width), int(height)
                        cv2.rectangle(frame, (ix, iy), (ix + iw, iy + ih), self.accent_color, 2)
                        
                        # Style Brackets
                        l = 20
                        cv2.line(frame, (ix, iy), (ix+l, iy), self.accent_color, 4)
                        cv2.line(frame, (ix, iy), (ix, iy+l), self.accent_color, 4)
                        cv2.line(frame, (ix+iw, iy), (ix+iw-l, iy), self.accent_color, 4)
                        cv2.line(frame, (ix+iw, iy), (ix+iw, iy+l), self.accent_color, 4)
                        
                        cv2.putText(frame, f"FACE: {int(score*100)}%", (ix, iy - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.accent_color, 1, cv2.LINE_AA)

            # Performance calculation
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time

            self.draw_ui(frame, fps, face_count)

            cv2.imshow('NULLPIXEL | Neural Anonymizer', frame)

            # Keyboard Handling
            key = cv2.waitKey(1) & 0xFF
            if key == 27: # ESC
                break
            elif key == ord('p') or key == ord('P'):
                self.pixelate = not self.pixelate
            elif key == ord('d') or key == ord('D'):
                self.debug = not self.debug
            elif key == ord('h') or key == ord('H'):
                self.show_hud = not self.show_hud
            elif key == ord('b') or key == ord('B'):
                self.remove_bg = not self.remove_bg
            elif key == ord('+') or key == ord('='):
                self.pixel_size = min(100, self.pixel_size + 5)
            elif key == ord('-') or key == ord('_'):
                self.pixel_size = max(5, self.pixel_size - 5)

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = NullPixel()
    app.run()
