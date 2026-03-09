import pygame
import cv2
import mediapipe as mp
import numpy as np
import sys
import os
import math
import random

# Initialize Pygame
pygame.init()
pygame.mixer.init() # Initialize mixer for sounds later

# Constants
WIDTH, HEIGHT = 1280, 720
FPS = 60

# Setup display
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Mediapipe Fruit Ninja")
clock = pygame.time.Clock()

# --- Assets Loading ---
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")

def load_image(filename, scale=None):
    path = os.path.join(ASSETS_DIR, filename)
    if not os.path.exists(path):
        print(f"Warning: image {path} not found.")
        return pygame.Surface((50, 50))
    img = pygame.image.load(path).convert_alpha()
    if scale:
        img = pygame.transform.scale(img, scale)
    return img

def find_and_load(prefix, scale=None):
    if not os.path.exists(ASSETS_DIR):
        return pygame.Surface((50, 50))
    for f in os.listdir(ASSETS_DIR):
        if f.startswith(prefix) and f.endswith(".png"):
            return load_image(f, scale)
    return pygame.Surface((50, 50))

bg_img = find_and_load("dojo_background", (WIDTH, HEIGHT))
apple_img = find_and_load("apple_sprite", (100, 100))
banana_img = find_and_load("banana_sprite", (100, 100))
watermelon_img = find_and_load("watermelon_sprite", (120, 120))
orange_img = find_and_load("orange_sprite", (100, 100))
bomb_img = find_and_load("bomb_sprite", (100, 100))

fruit_images = [apple_img, banana_img, watermelon_img, orange_img]

# --- Mediapipe Setup ---
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Hand Landmarker
hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    num_hands=1,
    running_mode=VisionRunningMode.IMAGE
)
hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(hand_options)

# Selfie Segmenter
seg_options = mp.tasks.vision.ImageSegmenterOptions(
    base_options=BaseOptions(model_asset_path='selfie_segmenter.task'),
    running_mode=VisionRunningMode.IMAGE,
    output_category_mask=True,
    output_confidence_masks=False
)
segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(seg_options)

# --- Webcam Setup ---
cap = cv2.VideoCapture(0)
# Use a smaller resolution for processing speed, upscale later
cam_width, cam_height = 640, 480
cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_height)

# --- Fonts Cache ---
_fonts = {}
def draw_text(surface, text, size, x, y, color=(255, 255, 255)):
    if size not in _fonts:
        _fonts[size] = pygame.font.SysFont('Arial', size, bold=True)
    text_surface = _fonts[size].render(text, True, color)
    text_rect = text_surface.get_rect()
    text_rect.midtop = (x, y)
    surface.blit(text_surface, text_rect)

# --- Game Logic Classes ---
class GameObject:
    def __init__(self, x, y, dx, dy, image, is_bomb=False):
        self.x = x
        self.y = y
        self.dx = dx
        self.dy = dy
        self.gravity = 0.25
        self.image = image
        self.rect = self.image.get_rect(center=(self.x, self.y))
        self.is_bomb = is_bomb
        self.active = True
        self.rotation = 0
        self.rot_speed = random.uniform(-3, 3)

    def update(self):
        self.dy += self.gravity
        self.x += self.dx
        self.y += self.dy
        self.rotation += self.rot_speed
        self.rect.center = (int(self.x), int(self.y))
        
        # Despawn if falls off screen
        if self.y > HEIGHT + 100:
            self.active = False

    def draw(self, surface):
        rotated_image = pygame.transform.rotate(self.image, self.rotation)
        new_rect = rotated_image.get_rect(center=self.image.get_rect(center=(int(self.x), int(self.y))).center)
        surface.blit(rotated_image, new_rect.topleft)

class HalfFruit(GameObject):
    def __init__(self, x, y, dx, dy, image):
        super().__init__(x, y, dx, dy, image, False)
        self.gravity = 0.3 # fall slightly faster
        self.rot_speed = random.uniform(-5, 5)

def spawn_object():
    x = random.randint(200, WIDTH - 200)
    y = HEIGHT + 50
    # aim somewhat towards the center 
    dx = (WIDTH/2 - x) * 0.01 + random.uniform(-2, 2)
    dy = random.uniform(-16, -12) # shoot up
    
    if random.random() < 0.2: # 20% chance of bomb
        return GameObject(x, y, dx, dy, bomb_img, True)
    else:
        img = random.choice(fruit_images)
        return GameObject(x, y, dx, dy, img, False)

def slice_fruit(fruit):
    # Split the fruit image vertically into two halves
    w, h = fruit.image.get_size()
    left_rect = pygame.Rect(0, 0, w//2, h)
    right_rect = pygame.Rect(w//2, 0, w - w//2, h)
    
    left_half = fruit.image.subsurface(left_rect)
    right_half = fruit.image.subsurface(right_rect)
    
    # create two half fruits that spread apart
    left_obj = HalfFruit(fruit.x - w//4, fruit.y, fruit.dx - 2, fruit.dy, left_half)
    right_obj = HalfFruit(fruit.x + w//4, fruit.y, fruit.dx + 2, fruit.dy, right_half)
    
    return left_obj, right_obj

def line_intersects_rect(p1, p2, rect):
    # simple bounding box check first
    min_x, max_x = min(p1[0], p2[0]), max(p1[0], p2[0])
    min_y, max_y = min(p1[1], p2[1]), max(p1[1], p2[1])
    
    if not rect.colliderect(pygame.Rect(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)):
        return False
        
    return rect.clipline(p1, p2)

# --- Engine ---
def process_frame_from_camera():
    success, frame = cap.read()
    if not success:
        return None, None, None

    # Flip horizontally for a mirror effect
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Process hand and selfie segmentation
    hand_results = hand_landmarker.detect(mp_image)
    seg_results = segmenter.segment(mp_image)

    return frame, hand_results, seg_results

def draw_silhouette(screen, seg_results, cam_width, cam_height):
    if not seg_results or not seg_results.category_mask:
        return

    # In selfie segmentation `category_mask`, person is typically > 0.
    # We squeeze because numpy_view() might return (H, W, 1)
    mask = np.squeeze(seg_results.category_mask.numpy_view()) > 0
    
    # Let's map this mask to a pygame surface with a dark tint
    shadow_color = [20, 20, 30, 180] 
    
    rgba_buffer = np.zeros((cam_height, cam_width, 4), dtype=np.uint8)
    rgba_buffer[mask] = shadow_color

    mask_surface = pygame.image.frombuffer(rgba_buffer.tobytes(), (cam_width, cam_height), 'RGBA')
    mask_surface = pygame.transform.scale(mask_surface, (WIDTH, HEIGHT))
    
    screen.blit(mask_surface, (0, 0))

def main():
    running = True

    score = 0
    strikes = 0
    game_over = False

    blade_trail = []
    active_objects = []
    half_objects = []

    spawn_timer = 0
    spawn_delay = 60 # frames (1 second at 60fps)

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                if event.key == pygame.K_r and game_over:
                    # Restart game
                    score = 0
                    strikes = 0
                    game_over = False
                    active_objects.clear()
                    half_objects.clear()
                    blade_trail.clear()
                    spawn_delay = 60

        # Read and process webcam
        frame, hand_results, seg_results = process_frame_from_camera()
        
        # Determine finger pos
        finger_pos = None
        if frame is not None and hand_results and hand_results.hand_landmarks:
            hand_landmarks = hand_results.hand_landmarks[0]
            tip = hand_landmarks[8] # index 8 is INDEX_FINGER_TIP
            finger_pos = (int(tip.x * WIDTH), int(tip.y * HEIGHT))

            blade_trail.append(finger_pos)
            if len(blade_trail) > 15:
                blade_trail.pop(0)
        else:
            if len(blade_trail) > 0:
                blade_trail.pop(0)

        # Update Game State
        if not game_over:
            # Spawning
            spawn_timer += 1
            if spawn_timer >= spawn_delay:
                active_objects.append(spawn_object())
                spawn_timer = 0
                # slightly increase difficulty
                spawn_delay = max(20, spawn_delay - 1)

            # Update falling objects
            for obj in active_objects[:]:
                obj.update()
                
                # Check for strikes (fruit drops)
                if not obj.active:
                    if not obj.is_bomb and obj.y > HEIGHT:
                        strikes += 1
                        if strikes >= 3:
                            game_over = True
                    active_objects.remove(obj)
                    
            # Collision detection with blade
            for obj in active_objects[:]:
                if len(blade_trail) > 1:
                    p1 = blade_trail[-1]
                    p2 = blade_trail[-2]
                    
                    if line_intersects_rect(p1, p2, obj.rect):
                        if obj.is_bomb:
                            game_over = True
                            active_objects.remove(obj)
                        else:
                            score += 10
                            left, right = slice_fruit(obj)
                            half_objects.extend([left, right])
                            active_objects.remove(obj)

            # Update half fruits
            for obj in half_objects[:]:
                obj.update()
                if not obj.active:
                    half_objects.remove(obj)

        # Drawing Phase
        if bg_img:
            screen.blit(bg_img, (0, 0))
        else:
            screen.fill((50, 50, 50))

        if frame is not None:
            # Player Silhouette drawn underneath gameplay objects
            draw_silhouette(screen, seg_results, frame.shape[1], frame.shape[0])

        # Draw objects
        for obj in active_objects:
            obj.draw(screen)
        for obj in half_objects:
            obj.draw(screen)

        # Draw Trail
        if len(blade_trail) > 1:
            line_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            for i in range(len(blade_trail) - 1):
                alpha = int(255 * (i / len(blade_trail)))
                color = (200, 255, 255, alpha)
                
                dist = math.hypot(blade_trail[i+1][0] - blade_trail[i][0], 
                                  blade_trail[i+1][1] - blade_trail[i][1])
                thickness = max(2, min(10, int(dist / 5)))
                
                pygame.draw.line(line_surf, color, blade_trail[i], blade_trail[i+1], thickness)
            screen.blit(line_surf, (0, 0))

        if finger_pos:
            pygame.draw.circle(screen, (255, 255, 255), finger_pos, 8)
            pygame.draw.circle(screen, (100, 200, 255), finger_pos, 12, 2)

        # Draw UI
        draw_text(screen, f"Score: {score}", 40, 100, 20)
        draw_text(screen, f"Strikes: {'X ' * strikes}", 40, WIDTH - 150, 20, color=(255, 100, 100))

        if game_over:
            # Draw game over overlay
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 150))
            screen.blit(overlay, (0, 0))
            draw_text(screen, "GAME OVER", 80, WIDTH//2, HEIGHT//2 - 50, color=(255, 50, 50))
            draw_text(screen, f"Final Score: {score}", 50, WIDTH//2, HEIGHT//2 + 20)
            draw_text(screen, "Press 'R' to Restart or ESC to quit", 30, WIDTH//2, HEIGHT//2 + 90)

        pygame.display.flip()
        clock.tick(FPS)

    cap.release()
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
