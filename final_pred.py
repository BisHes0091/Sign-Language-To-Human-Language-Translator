# Importing Libraries
import numpy as np
import math
import cv2
import os, sys
import traceback
import pyttsx3
import tempfile
from gtts import gTTS
import pygame
from keras.models import load_model
from cvzone.HandTrackingModule import HandDetector
from string import ascii_uppercase
import enchant
ddd=enchant.Dict("en_US")
hd = HandDetector(maxHands=2, detectionCon=0.8)  # Increased detection confidence
hd2 = HandDetector(maxHands=1)
import tkinter as tk
from PIL import Image, ImageTk

offset=29

os.environ["THEANO_FLAGS"] = "device=cuda, assert_no_cpu_op=True"

# Initialize pygame mixer for audio playback
pygame.mixer.init()

class Application:

    def __init__(self):
        self.vs = cv2.VideoCapture(0)
        self.current_image = None
        self.model = load_model('cnn8grps_rad1_model.h5')
        
        self.ct = {}
        self.ct['blank'] = 0
        self.blank_flag = 0
        self.space_flag=False
        self.next_flag=True
        self.prev_char=""
        self.count=-1
        self.ten_prev_char=[]
        for i in range(10):
            self.ten_prev_char.append(" ")

        for i in ascii_uppercase:
            self.ct[i] = 0
        print("Loaded model from disk")

        self.root = tk.Tk()
        self.root.title("Sign Language To Text Conversion")
        self.root.protocol('WM_DELETE_WINDOW', self.destructor)
        self.root.geometry("1300x700")

        self.panel = tk.Label(self.root)
        self.panel.place(x=100, y=3, width=480, height=640)

        self.panel2 = tk.Label(self.root)  # initialize image panel
        self.panel2.place(x=700, y=115, width=400, height=400)

        self.T = tk.Label(self.root)
        self.T.place(x=60, y=5)
        self.T.config(text="Sign Language To Text Conversion", font=("Courier", 30, "bold"))

        self.panel3 = tk.Label(self.root)  # Current Symbol
        self.panel3.place(x=280, y=585)

        self.T1 = tk.Label(self.root)
        self.T1.place(x=10, y=580)
        self.T1.config(text="Character :", font=("Courier", 30, "bold"))

        self.panel5 = tk.Label(self.root)  # Sentence
        self.panel5.place(x=260, y=632)

        self.T3 = tk.Label(self.root)
        self.T3.place(x=10, y=632)
        self.T3.config(text="Sentence :", font=("Courier", 30, "bold"))

        self.T4 = tk.Label(self.root)
        self.T4.place(x=10, y=700)
        self.T4.config(text="Suggestions :", fg="red", font=("Courier", 30, "bold"))

        self.b1=tk.Button(self.root)
        self.b1.place(x=390,y=700)

        self.b2 = tk.Button(self.root)
        self.b2.place(x=590, y=700)

        self.b3 = tk.Button(self.root)
        self.b3.place(x=790, y=700)

        self.b4 = tk.Button(self.root)
        self.b4.place(x=990, y=700)

        self.speak = tk.Button(self.root)
        self.speak.place(x=1305, y=630)
        self.speak.config(text="Speak", font=("Courier", 20), wraplength=100, command=self.speak_fun)

        self.clear = tk.Button(self.root)
        self.clear.place(x=1205, y=630)
        self.clear.config(text="Clear", font=("Courier", 20), wraplength=100, command=self.clear_fun)

        self.str = " "
        self.ccc=0
        self.word = " "
        self.current_symbol = "C"
        self.photo = "Empty"

        self.word1=" "
        self.word2 = " "
        self.word3 = " "
        self.word4 = " "

        # Namaste detection variables
        self.namaste_detected = False
        self.namaste_cooldown = 0
        self.namaste_frame_count = 0
        self.last_namaste_time = 0

        self.video_loop()

    def detect_namaste(self, hands, frame):
        """Detect Namaste gesture - both hands joined together in prayer position"""
        if len(hands) == 2:
            hand1, hand2 = hands[0], hands[1]
            
            # Get landmarks for both hands
            lmList1 = hand1['lmList']
            lmList2 = hand2['lmList']
            
            if len(lmList1) >= 21 and len(lmList2) >= 21:
                # Get palm centers (wrist points)
                wrist1 = lmList1[0]  # Wrist point
                wrist2 = lmList2[0]  # Wrist point
                
                # Calculate distance between wrists
                wrist_distance = math.sqrt((wrist1[0] - wrist2[0])**2 + 
                                         (wrist1[1] - wrist2[1])**2)
                
                # Check fingertip distances - for Namaste, fingertips should be close
                fingertip_pairs = [
                    (8, 8),   # Index fingertips
                    (12, 12), # Middle fingertips  
                    (16, 16), # Ring fingertips
                    (20, 20)  # Pinky fingertips
                ]
                
                fingertip_distances = []
                for tip1, tip2 in fingertip_pairs:
                    if tip1 < len(lmList1) and tip2 < len(lmList2):
                        dist = math.sqrt((lmList1[tip1][0] - lmList2[tip2][0])**2 + 
                                       (lmList1[tip1][1] - lmList2[tip2][1])**2)
                        fingertip_distances.append(dist)
                
                if fingertip_distances:
                    avg_fingertip_distance = np.mean(fingertip_distances)
                    max_fingertip_distance = max(fingertip_distances)
                else:
                    return False
                
                # Check if hands are vertical (prayer position)
                # Use middle finger MCP to wrist vector to determine orientation
                hand1_vertical = self.is_hand_vertical(lmList1)
                hand2_vertical = self.is_hand_vertical(lmList2)
                
                # Check if hands are at similar height
                height_diff = abs(wrist1[1] - wrist2[1])
                
                # Check palm facing direction (for Namaste, palms should face each other)
                palm_facing_each_other = self.are_palms_facing_each_other(lmList1, lmList2)
                
                # Debug information
                debug_text = [
                    f"Hands: {len(hands)}",
                    f"Wrist Dist: {wrist_distance:.1f}",
                    f"Fingertip Dist: {avg_fingertip_distance:.1f}",
                    f"Height Diff: {height_diff:.1f}",
                    f"Hand1 Vertical: {hand1_vertical}",
                    f"Hand2 Vertical: {hand2_vertical}",
                    f"Palms Facing: {palm_facing_each_other}"
                ]
                
                # Draw debug info on frame
                for i, text in enumerate(debug_text):
                    cv2.putText(frame, text, (10, 30 + i*25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Namaste detection conditions - relaxed for better detection
                if (wrist_distance < 250 and 
                    avg_fingertip_distance < 100 and 
                    max_fingertip_distance < 150 and
                    height_diff < 200 and
                    hand1_vertical and 
                    hand2_vertical and
                    palm_facing_each_other):
                    
                    # Draw Namaste detection indicator
                    cv2.putText(frame, "NAMASTE DETECTED!", (50, 300), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                    
                    # Draw connection lines between fingertips
                    for tip1, tip2 in fingertip_pairs:
                        if tip1 < len(lmList1) and tip2 < len(lmList2):
                            cv2.line(frame, 
                                    (int(lmList1[tip1][0]), int(lmList1[tip1][1])),
                                    (int(lmList2[tip2][0]), int(lmList2[tip2][1])),
                                    (0, 255, 255), 2)
                    
                    return True
        
        return False

    def is_hand_vertical(self, landmarks):
        """Check if hand is in vertical position (for prayer)"""
        if len(landmarks) >= 9:
            wrist = landmarks[0]
            middle_mcp = landmarks[9]
            
            # Calculate angle from vertical
            dx = middle_mcp[0] - wrist[0]
            dy = middle_mcp[1] - wrist[1]
            
            if dx == 0:
                return True
                
            angle = abs(math.degrees(math.atan2(dy, dx)))
            # Consider vertical if within 45 degrees of vertical (90 degrees)
            return 45 <= angle <= 135
        
        return False

    def are_palms_facing_each_other(self, landmarks1, landmarks2):
        """Check if palms are facing each other"""
        if len(landmarks1) >= 21 and len(landmarks2) >= 21:
            # Get palm normal vectors
            palm_normal1 = self.get_palm_normal(landmarks1)
            palm_normal2 = self.get_palm_normal(landmarks2)
            
            # For palms facing each other, normals should point towards each other
            # Simplified: check if hands are on opposite sides
            wrist1 = landmarks1[0]
            wrist2 = landmarks2[0]
            
            # If wrists are close and hands are vertical, assume palms facing
            wrist_distance = math.sqrt((wrist1[0]-wrist2[0])**2 + (wrist1[1]-wrist2[1])**2)
            return wrist_distance < 250
        
        return False

    def get_palm_normal(self, landmarks):
        """Calculate palm normal vector"""
        if len(landmarks) >= 21:
            # Use wrist, index mcp, and pinky mcp to estimate palm plane
            wrist = landmarks[0]
            index_mcp = landmarks[5]
            pinky_mcp = landmarks[17]
            
            # Calculate vectors
            v1 = np.array([index_mcp[0]-wrist[0], index_mcp[1]-wrist[1]])
            v2 = np.array([pinky_mcp[0]-wrist[0], pinky_mcp[1]-wrist[1]])
            
            # Normal vector (perpendicular to palm)
            normal = np.array([-v1[1]-v2[1], v1[0]+v2[0]])
            norm = np.linalg.norm(normal)
            if norm > 0:
                normal = normal / norm
            return normal
        
        return np.array([0, 0])

    def video_loop(self):
        try:
            ok, frame = self.vs.read()
            if not ok:
                self.root.after(1, self.video_loop)
                return
                
            cv2image = cv2.flip(frame, 1)
            frame_with_debug = cv2image.copy()
            
            # Namaste detection with cooldown
            if self.namaste_cooldown > 0:
                self.namaste_cooldown -= 1
            
            if cv2image.any:
                hands = hd.findHands(cv2image, draw=False, flipType=True)
                cv2image_copy = np.array(cv2image)
                cv2image = cv2.cvtColor(cv2image, cv2.COLOR_BGR2RGB)
                
                # Check for Namaste gesture (only if cooldown is 0)
                if hands and len(hands) == 2 and self.namaste_cooldown == 0:
                    if self.detect_namaste(hands, frame_with_debug):
                        self.namaste_frame_count += 1
                        # Require 3 consecutive frames for stable detection
                        if self.namaste_frame_count >= 3:
                            self.namaste_detected = True
                            self.namaste_cooldown = 60  # 60 frames cooldown (about 2 seconds)
                            self.namaste_frame_count = 0
                            
                            # Add "Namaste" to the text
                            if self.str.strip():
                                if not self.str.endswith(" "):
                                    self.str += " "
                                self.str += "Namaste"
                            else:
                                self.str = "Namaste"
                            print("Namaste detected and added to text!")
                            
                            # Visual feedback
                            cv2.putText(frame_with_debug, "NAMASTE ADDED!", (200, 100), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                    else:
                        self.namaste_frame_count = max(0, self.namaste_frame_count - 1)
                else:
                    self.namaste_frame_count = 0
                
                # Update main camera view with debug info
                frame_with_debug_rgb = cv2.cvtColor(frame_with_debug, cv2.COLOR_BGR2RGB)
                self.current_image = Image.fromarray(frame_with_debug_rgb)
                imgtk = ImageTk.PhotoImage(image=self.current_image)
                self.panel.imgtk = imgtk
                self.panel.config(image=imgtk)

                # Only process single hand for alphabet detection when not in Namaste cooldown
                if hands and len(hands) == 1 and self.namaste_cooldown == 0:
                    hand = hands[0]
                    x, y, w, h = hand['bbox']
                    # Ensure crop coordinates are valid
                    y_start = max(0, y - offset)
                    y_end = min(cv2image_copy.shape[0], y + h + offset)
                    x_start = max(0, x - offset)
                    x_end = min(cv2image_copy.shape[1], x + w + offset)
                    
                    if y_end > y_start and x_end > x_start:
                        image = cv2image_copy[y_start:y_end, x_start:x_end]
                        
                        # Check if image is not empty
                        if image.size > 0 and image.shape[0] > 10 and image.shape[1] > 10:
                            white = cv2.imread("white.jpg")
                            if white is None:
                                # Create white background if image not found
                                white = np.ones((400, 400, 3), dtype=np.uint8) * 255
                            
                            handz = hd2.findHands(image, draw=False, flipType=True)
                            self.ccc += 1
                            if handz:
                                hand = handz[0]
                                self.pts = hand['lmList']

                                os = ((400 - w) // 2) - 15
                                os1 = ((400 - h) // 2) - 15
                                
                                # Draw hand skeleton
                                connections = [
                                    (0, 1, 2, 3, 4),    # Thumb
                                    (0, 5, 6, 7, 8),    # Index
                                    (0, 9, 10, 11, 12), # Middle
                                    (0, 13, 14, 15, 16), # Ring
                                    (0, 17, 18, 19, 20)  # Pinky
                                ]
                                
                                for connection in connections:
                                    for i in range(len(connection)-1):
                                        start_idx = connection[i]
                                        end_idx = connection[i+1]
                                        if start_idx < len(self.pts) and end_idx < len(self.pts):
                                            cv2.line(white, 
                                                    (int(self.pts[start_idx][0] + os), int(self.pts[start_idx][1] + os1)),
                                                    (int(self.pts[end_idx][0] + os), int(self.pts[end_idx][1] + os1)),
                                                    (0, 255, 0), 3)

                                # Draw landmarks
                                for i in range(min(21, len(self.pts))):
                                    cv2.circle(white, 
                                              (int(self.pts[i][0] + os), int(self.pts[i][1] + os1)), 
                                              2, (0, 0, 255), 1)

                                res = white
                                self.predict(res)

                                self.current_image2 = Image.fromarray(res)
                                imgtk = ImageTk.PhotoImage(image=self.current_image2)

                                self.panel2.imgtk = imgtk
                                self.panel2.config(image=imgtk)

                                self.panel3.config(text=self.current_symbol, font=("Courier", 30))

                                self.b1.config(text=self.word1, font=("Courier", 20), wraplength=825, command=self.action1)
                                self.b2.config(text=self.word2, font=("Courier", 20), wraplength=825,  command=self.action2)
                                self.b3.config(text=self.word3, font=("Courier", 20), wraplength=825,  command=self.action3)
                                self.b4.config(text=self.word4, font=("Courier", 20), wraplength=825,  command=self.action4)

                self.panel5.config(text=self.str, font=("Courier", 30), wraplength=1025)
                
        except Exception as e:
            print(f"Error in video loop: {e}")
            traceback.print_exc()
            
        finally:
            self.root.after(1, self.video_loop)

    def distance(self,x,y):
        return math.sqrt(((x[0] - y[0]) ** 2) + ((x[1] - y[1]) ** 2))

    def action1(self):
        idx_space = self.str.rfind(" ")
        idx_word = self.str.find(self.word, idx_space)
        last_idx = len(self.str)
        self.str = self.str[:idx_word]
        self.str = self.str + self.word1.upper()

    def action2(self):
        idx_space = self.str.rfind(" ")
        idx_word = self.str.find(self.word, idx_space)
        last_idx = len(self.str)
        self.str=self.str[:idx_word]
        self.str=self.str+self.word2.upper()

    def action3(self):
        idx_space = self.str.rfind(" ")
        idx_word = self.str.find(self.word, idx_space)
        last_idx = len(self.str)
        self.str = self.str[:idx_word]
        self.str = self.str + self.word3.upper()

    def action4(self):
        idx_space = self.str.rfind(" ")
        idx_word = self.str.find(self.word, idx_space)
        last_idx = len(self.str)
        self.str = self.str[:idx_word]
        self.str = self.str + self.word4.upper()

    def speak_fun(self):
        """Reliable TTS using gTTS with Indian English accent"""
        try:
            text_to_speak = self.str.strip()
            if not text_to_speak:
                print("No text to speak")
                return
                
            print(f"Speaking: {text_to_speak}")
            
            # Create temporary audio file with Indian English accent
            tts = gTTS(text=text_to_speak, lang='en', tld='co.in', slow=False)
            
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
                temp_file = fp.name
            
            # Save the audio file
            tts.save(temp_file)
            
            # Load and play using pygame
            pygame.mixer.music.load(temp_file)
            pygame.mixer.music.play()
            
            # Wait for playback to finish
            while pygame.mixer.music.get_busy():
                pygame.time.wait(100)
            
            # Clean up
            try:
                os.unlink(temp_file)
            except:
                pass
                
            print("Speech completed successfully with Indian accent")
            
        except Exception as e:
            print(f"gTTS with Indian accent failed: {e}")
            # Fallback to regular English
            try:
                print("Trying regular gTTS...")
                tts = gTTS(text=text_to_speak, lang='en', slow=False)
                
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
                    temp_file = fp.name
                
                tts.save(temp_file)
                pygame.mixer.music.load(temp_file)
                pygame.mixer.music.play()
                
                while pygame.mixer.music.get_busy():
                    pygame.time.wait(100)
                    
                try:
                    os.unlink(temp_file)
                except:
                    pass
                    
            except Exception as e2:
                print(f"gTTS fallback also failed: {e2}")
                # Final fallback to pyttsx3
                try:
                    print("Trying pyttsx3 fallback...")
                    engine = pyttsx3.init()
                    
                    # Configure for better Indian English pronunciation
                    voices = engine.getProperty('voices')
                    # Try to find a Indian English voice if available
                    for voice in voices:
                        if 'india' in voice.name.lower() or 'indian' in voice.name.lower():
                            engine.setProperty('voice', voice.id)
                            break
                    
                    engine.setProperty("rate", 150)  # Slightly slower for clarity
                    engine.say(self.str)
                    engine.runAndWait()
                    engine.stop()
                except Exception as e3:
                    print(f"All TTS methods failed: {e3}")

    def clear_fun(self):
        self.str=" "
        self.word1 = " "
        self.word2 = " "
        self.word3 = " "
        self.word4 = " "

    def predict(self, test_image):
        try:
            white=test_image
            if white.shape != (400, 400, 3):
                white = cv2.resize(white, (400, 400))
            white = white.reshape(1, 400, 400, 3)
            prob = np.array(self.model.predict(white)[0], dtype='float32')
            ch1 = np.argmax(prob, axis=0)
            prob[ch1] = 0
            ch2 = np.argmax(prob, axis=0)
            prob[ch2] = 0
            ch3 = np.argmax(prob, axis=0)
            prob[ch3] = 0

            pl = [ch1, ch2]

            # condition for [Aemnst]
            l = [[5, 2], [5, 3], [3, 5], [3, 6], [3, 0], [3, 2], [6, 4], [6, 1], [6, 2], [6, 6], [6, 7], [6, 0], [6, 5],
                 [4, 1], [1, 0], [1, 1], [6, 3], [1, 6], [5, 6], [5, 1], [4, 5], [1, 4], [1, 5], [2, 0], [2, 6], [4, 6],
                 [1, 0], [5, 7], [1, 6], [6, 1], [7, 6], [2, 5], [7, 1], [5, 4], [7, 0], [7, 5], [7, 2]]
            if pl in l:
                if (self.pts[6][1] < self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]):
                    ch1 = 0

            # condition for [o][s]
            l = [[2, 2], [2, 1]]
            if pl in l:
                if (self.pts[5][0] < self.pts[4][0]):
                    ch1 = 0

            # condition for [c0][aemnst]
            l = [[0, 0], [0, 6], [0, 2], [0, 5], [0, 1], [0, 7], [5, 2], [7, 6], [7, 1]]
            pl = [ch1, ch2]
            if pl in l:
                if (self.pts[0][0] > self.pts[8][0] and self.pts[0][0] > self.pts[4][0] and self.pts[0][0] > self.pts[12][0] and self.pts[0][0] > self.pts[16][0] and self.pts[0][0] > self.pts[20][0]) and self.pts[5][0] > self.pts[4][0]:
                    ch1 = 2

            # condition for [c0][aemnst]
            l = [[6, 0], [6, 6], [6, 2]]
            pl = [ch1, ch2]
            if pl in l:
                if self.distance(self.pts[8], self.pts[16]) < 52:
                    ch1 = 2

            # condition for [gh][bdfikruvw]
            l = [[1, 4], [1, 5], [1, 6], [1, 3], [1, 0]]
            pl = [ch1, ch2]

            if pl in l:
                if self.pts[6][1] > self.pts[8][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1] and self.pts[0][0] < self.pts[8][0] and self.pts[0][0] < self.pts[12][0] and self.pts[0][0] < self.pts[16][0] and self.pts[0][0] < self.pts[20][0]:
                    ch1 = 3

            # con for [gh][l]
            l = [[4, 6], [4, 1], [4, 5], [4, 3], [4, 7]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[4][0] > self.pts[0][0]:
                    ch1 = 3

            # con for [gh][pqz]
            l = [[5, 3], [5, 0], [5, 7], [5, 4], [5, 2], [5, 1], [5, 5]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[2][1] + 15 < self.pts[16][1]:
                    ch1 = 3

            # con for [l][x]
            l = [[6, 4], [6, 1], [6, 2]]
            pl = [ch1, ch2]
            if pl in l:
                if self.distance(self.pts[4], self.pts[11]) > 55:
                    ch1 = 4

            # con for [l][d]
            l = [[1, 4], [1, 6], [1, 1]]
            pl = [ch1, ch2]
            if pl in l:
                if (self.distance(self.pts[4], self.pts[11]) > 50) and (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]):
                    ch1 = 4

            # con for [l][gh]
            l = [[3, 6], [3, 4]]
            pl = [ch1, ch2]
            if pl in l:
                if (self.pts[4][0] < self.pts[0][0]):
                    ch1 = 4

            # con for [l][c0]
            l = [[2, 2], [2, 5], [2, 4]]
            pl = [ch1, ch2]
            if pl in l:
                if (self.pts[1][0] < self.pts[12][0]):
                    ch1 = 4

            # con for [gh][z]
            l = [[3, 6], [3, 5], [3, 4]]
            pl = [ch1, ch2]
            if pl in l:
                if (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]) and self.pts[4][1] > self.pts[10][1]:
                    ch1 = 5

            # con for [gh][pq]
            l = [[3, 2], [3, 1], [3, 6]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[4][1] + 17 > self.pts[8][1] and self.pts[4][1] + 17 > self.pts[12][1] and self.pts[4][1] + 17 > self.pts[16][1] and self.pts[4][1] + 17 > self.pts[20][1]:
                    ch1 = 5

            # con for [l][pqz]
            l = [[4, 4], [4, 5], [4, 2], [7, 5], [7, 6], [7, 0]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[4][0] > self.pts[0][0]:
                    ch1 = 5

            # con for [pqz][aemnst]
            l = [[0, 2], [0, 6], [0, 1], [0, 5], [0, 0], [0, 7], [0, 4], [0, 3], [2, 7]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[0][0] < self.pts[8][0] and self.pts[0][0] < self.pts[12][0] and self.pts[0][0] < self.pts[16][0] and self.pts[0][0] < self.pts[20][0]:
                    ch1 = 5

            # con for [pqz][yj]
            l = [[5, 7], [5, 2], [5, 6]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[3][0] < self.pts[0][0]:
                    ch1 = 7

            # con for [l][yj]
            l = [[4, 6], [4, 2], [4, 4], [4, 1], [4, 5], [4, 7]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[6][1] < self.pts[8][1]:
                    ch1 = 7

            # con for [x][yj]
            l = [[6, 7], [0, 7], [0, 1], [0, 0], [6, 4], [6, 6], [6, 5], [6, 1]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[18][1] > self.pts[20][1]:
                    ch1 = 7

            # condition for [x][aemnst]
            l = [[0, 4], [0, 2], [0, 3], [0, 1], [0, 6]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[5][0] > self.pts[16][0]:
                    ch1 = 6

            # condition for [yj][x]
            l = [[7, 2]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[18][1] < self.pts[20][1] and self.pts[8][1] < self.pts[10][1]:
                    ch1 = 6

            # condition for [c0][x]
            l = [[2, 1], [2, 2], [2, 6], [2, 7], [2, 0]]
            pl = [ch1, ch2]
            if pl in l:
                if self.distance(self.pts[8], self.pts[16]) > 50:
                    ch1 = 6

            # con for [l][x]
            l = [[4, 6], [4, 2], [4, 1], [4, 4]]
            pl = [ch1, ch2]
            if pl in l:
                if self.distance(self.pts[4], self.pts[11]) < 60:
                    ch1 = 6

            # con for [x][d]
            l = [[1, 4], [1, 6], [1, 0], [1, 2]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[5][0] - self.pts[4][0] - 15 > 0:
                    ch1 = 6

            # con for [b][pqz]
            l = [[5, 0], [5, 1], [5, 4], [5, 5], [5, 6], [6, 1], [7, 6], [0, 2], [7, 1], [7, 4], [6, 6], [7, 2], [5, 0], [6, 3], [6, 4], [7, 5], [7, 2]]
            pl = [ch1, ch2]
            if pl in l:
                if (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] > self.pts[16][1] and self.pts[18][1] > self.pts[20][1]):
                    ch1 = 1

            # con for [f][pqz]
            l = [[6, 1], [6, 0], [0, 3], [6, 4], [2, 2], [0, 6], [6, 2], [7, 6], [4, 6], [4, 1], [4, 2], [0, 2], [7, 1], [7, 4], [6, 6], [7, 2], [7, 5], [7, 2]]
            pl = [ch1, ch2]
            if pl in l:
                if (self.pts[6][1] < self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] > self.pts[16][1] and self.pts[18][1] > self.pts[20][1]):
                    ch1 = 1

            l = [[6, 1], [6, 0], [4, 2], [4, 1], [4, 6], [4, 4]]
            pl = [ch1, ch2]
            if pl in l:
                if (self.pts[10][1] > self.pts[12][1] and self.pts[14][1] > self.pts[16][1] and self.pts[18][1] > self.pts[20][1]):
                    ch1 = 1

            # con for [d][pqz]
            l = [[5, 0], [3, 4], [3, 0], [3, 1], [3, 5], [5, 5], [5, 4], [5, 1], [7, 6]]
            pl = [ch1, ch2]
            if pl in l:
                if ((self.pts[6][1] > self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]) and (self.pts[2][0] < self.pts[0][0]) and self.pts[4][1] > self.pts[14][1]):
                    ch1 = 1

            l = [[4, 1], [4, 2], [4, 4]]
            pl = [ch1, ch2]
            if pl in l:
                if (self.distance(self.pts[4], self.pts[11]) < 50) and (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]):
                    ch1 = 1

            l = [[3, 4], [3, 0], [3, 1], [3, 5], [3, 6]]
            pl = [ch1, ch2]
            if pl in l:
                if ((self.pts[6][1] > self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]) and (self.pts[2][0] < self.pts[0][0]) and self.pts[14][1] < self.pts[4][1]):
                    ch1 = 1

            l = [[6, 6], [6, 4], [6, 1], [6, 2]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[5][0] - self.pts[4][0] - 15 < 0:
                    ch1 = 1

            # con for [i][pqz]
            l = [[5, 4], [5, 5], [5, 1], [0, 3], [0, 7], [5, 0], [0, 2], [6, 2], [7, 5], [7, 1], [7, 6], [7, 7]]
            pl = [ch1, ch2]
            if pl in l:
                if ((self.pts[6][1] < self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] > self.pts[20][1])):
                    ch1 = 1

            # con for [yj][bfdi]
            l = [[1, 5], [1, 7], [1, 1], [1, 6], [1, 3], [1, 0]]
            pl = [ch1, ch2]
            if pl in l:
                if (self.pts[4][0] < self.pts[5][0] + 15) and ((self.pts[6][1] < self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] > self.pts[20][1])):
                    ch1 = 7

            # con for [uvr]
            l = [[5, 5], [5, 0], [5, 4], [5, 1], [4, 6], [4, 1], [7, 6], [3, 0], [3, 5]]
            pl = [ch1, ch2]
            if pl in l:
                if ((self.pts[6][1] > self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1])) and self.pts[4][1] > self.pts[14][1]:
                    ch1 = 1

            # con for [w]
            fg = 13
            l = [[3, 5], [3, 0], [3, 6], [5, 1], [4, 1], [2, 0], [5, 0], [5, 5]]
            pl = [ch1, ch2]
            if pl in l:
                if not (self.pts[0][0] + fg < self.pts[8][0] and self.pts[0][0] + fg < self.pts[12][0] and self.pts[0][0] + fg < self.pts[16][0] and self.pts[0][0] + fg < self.pts[20][0]) and not (self.pts[0][0] > self.pts[8][0] and self.pts[0][0] > self.pts[12][0] and self.pts[0][0] > self.pts[16][0] and self.pts[0][0] > self.pts[20][0]) and self.distance(self.pts[4], self.pts[11]) < 50:
                    ch1 = 1

            # con for [w]
            l = [[5, 0], [5, 5], [0, 1]]
            pl = [ch1, ch2]
            if pl in l:
                if self.pts[6][1] > self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] > self.pts[16][1]:
                    ch1 = 1

            # -------------------------condn for 8 groups  ends

            # -------------------------condn for subgroups  starts
            if ch1 == 0:
                ch1 = 'S'
                if self.pts[4][0] < self.pts[6][0] and self.pts[4][0] < self.pts[10][0] and self.pts[4][0] < self.pts[14][0] and self.pts[4][0] < self.pts[18][0]:
                    ch1 = 'A'
                if self.pts[4][0] > self.pts[6][0] and self.pts[4][0] < self.pts[10][0] and self.pts[4][0] < self.pts[14][0] and self.pts[4][0] < self.pts[18][0] and self.pts[4][1] < self.pts[14][1] and self.pts[4][1] < self.pts[18][1]:
                    ch1 = 'T'
                if self.pts[4][1] > self.pts[8][1] and self.pts[4][1] > self.pts[12][1] and self.pts[4][1] > self.pts[16][1] and self.pts[4][1] > self.pts[20][1]:
                    ch1 = 'E'
                if self.pts[4][0] > self.pts[6][0] and self.pts[4][0] > self.pts[10][0] and self.pts[4][0] > self.pts[14][0] and self.pts[4][1] < self.pts[18][1]:
                    ch1 = 'M'
                if self.pts[4][0] > self.pts[6][0] and self.pts[4][0] > self.pts[10][0] and self.pts[4][1] < self.pts[18][1] and self.pts[4][1] < self.pts[14][1]:
                    ch1 = 'N'

            if ch1 == 2:
                if self.distance(self.pts[12], self.pts[4]) > 42:
                    ch1 = 'C'
                else:
                    ch1 = 'O'

            if ch1 == 3:
                if (self.distance(self.pts[8], self.pts[12])) > 72:
                    ch1 = 'G'
                else:
                    ch1 = 'H'

            if ch1 == 7:
                if self.distance(self.pts[8], self.pts[4]) > 42:
                    ch1 = 'Y'
                else:
                    ch1 = 'J'

            if ch1 == 4:
                ch1 = 'L'

            if ch1 == 6:
                ch1 = 'X'

            if ch1 == 5:
                if self.pts[4][0] > self.pts[12][0] and self.pts[4][0] > self.pts[16][0] and self.pts[4][0] > self.pts[20][0]:
                    if self.pts[8][1] < self.pts[5][1]:
                        ch1 = 'Z'
                    else:
                        ch1 = 'Q'
                else:
                    ch1 = 'P'

            if ch1 == 1:
                if (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] > self.pts[16][1] and self.pts[18][1] > self.pts[20][1]):
                    ch1 = 'B'
                if (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]):
                    ch1 = 'D'
                if (self.pts[6][1] < self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] > self.pts[16][1] and self.pts[18][1] > self.pts[20][1]):
                    ch1 = 'F'
                if (self.pts[6][1] < self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] > self.pts[20][1]):
                    ch1 = 'I'
                if (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] > self.pts[16][1] and self.pts[18][1] < self.pts[20][1]):
                    ch1 = 'W'
                if (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]) and self.pts[4][1] < self.pts[9][1]:
                    ch1 = 'K'
                if ((self.distance(self.pts[8], self.pts[12]) - self.distance(self.pts[6], self.pts[10])) < 8) and (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]):
                    ch1 = 'U'
                if ((self.distance(self.pts[8], self.pts[12]) - self.distance(self.pts[6], self.pts[10])) >= 8) and (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]) and (self.pts[4][1] > self.pts[9][1]):
                    ch1 = 'V'
                if (self.pts[8][0] > self.pts[12][0]) and (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] < self.pts[20][1]):
                    ch1 = 'R'

            if ch1 == 1 or ch1 =='E' or ch1 =='S' or ch1 =='X' or ch1 =='Y' or ch1 =='B':
                if (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] < self.pts[12][1] and self.pts[14][1] < self.pts[16][1] and self.pts[18][1] > self.pts[20][1]):
                    ch1=" "

            if ch1 == 'E' or ch1=='Y' or ch1=='B':
                if (self.pts[4][0] < self.pts[5][0]) and (self.pts[6][1] > self.pts[8][1] and self.pts[10][1] > self.pts[12][1] and self.pts[14][1] > self.pts[16][1] and self.pts[18][1] > self.pts[20][1]):
                    ch1="next"

            if ch1 == 'Next' or 'B' or 'C' or 'H' or 'F' or 'X':
                if (self.pts[0][0] > self.pts[8][0] and self.pts[0][0] > self.pts[12][0] and self.pts[0][0] > self.pts[16][0] and self.pts[0][0] > self.pts[20][0]) and (self.pts[4][1] < self.pts[8][1] and self.pts[4][1] < self.pts[12][1] and self.pts[4][1] < self.pts[16][1] and self.pts[4][1] < self.pts[20][1]) and (self.pts[4][1] < self.pts[6][1] and self.pts[4][1] < self.pts[10][1] and self.pts[4][1] < self.pts[14][1] and self.pts[4][1] < self.pts[18][1]):
                    ch1 = 'Backspace'

            if ch1=="next" and self.prev_char!="next":
                if self.ten_prev_char[(self.count-2)%10]!="next":
                    if self.ten_prev_char[(self.count-2)%10]=="Backspace":
                        self.str=self.str[0:-1]
                    else:
                        if self.ten_prev_char[(self.count - 2) % 10] != "Backspace":
                            self.str = self.str + self.ten_prev_char[(self.count-2)%10]
                else:
                    if self.ten_prev_char[(self.count - 0) % 10] != "Backspace":
                        self.str = self.str + self.ten_prev_char[(self.count - 0) % 10]

            if ch1=="  " and self.prev_char!="  ":
                self.str = self.str + "  "

            self.prev_char=ch1
            self.current_symbol=ch1
            self.count += 1
            self.ten_prev_char[self.count%10]=ch1

            if len(self.str.strip())!=0:
                st=self.str.rfind(" ")
                ed=len(self.str)
                word=self.str[st+1:ed]
                self.word=word
                if len(word.strip())!=0:
                    try:
                        ddd.check(word)
                        lenn = len(ddd.suggest(word))
                        if lenn >= 4:
                            self.word4 = ddd.suggest(word)[3]
                        if lenn >= 3:
                            self.word3 = ddd.suggest(word)[2]
                        if lenn >= 2:
                            self.word2 = ddd.suggest(word)[1]
                        if lenn >= 1:
                            self.word1 = ddd.suggest(word)[0]
                    except:
                        self.word1 = " "
                        self.word2 = " "
                        self.word3 = " "
                        self.word4 = " "
                else:
                    self.word1 = " "
                    self.word2 = " "
                    self.word3 = " "
                    self.word4 = " "
                    
        except Exception as e:
            print(f"Error in predict: {e}")

    def destructor(self):
        print(self.ten_prev_char)
        self.root.destroy()
        self.vs.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()

print("Starting Application...")

(Application()).root.mainloop()