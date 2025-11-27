import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import threading
import time
import mediapipe as mp
import numpy as np 

from utils import detect_pose, draw_landmarks, get_keypoints, analyze_pullup, check_form, generate_report

class PullUpAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Pull-Up Analyzer")
        self.root.geometry("1024x768") 
        self.root.resizable(False, False) 
        
        self.pose = mp.solutions.pose.Pose(static_image_mode=False, 
                                           model_complexity=1, 
                                           min_detection_confidence=0.5, 
                                           min_tracking_confidence=0.5)

       
        self.counter = 0
        self.stage = "down" 
        self.correct_count = 0
        self.min_angle_frame = 180 
        self.max_angle_frame = 0    
        self.last_rep_time = 0.0
        self.feedback = "Mulai latihan pull-up Anda"
        self.analyzing = False
        self.paused = False
        self.current_angle_display = 0 
        self.current_keypoints = None 
        self.peak_angle_at_rep = None 
        self.last_counted_rep = 0 
        self.all_incorrect_reasons = []

        self.setup_ui()

    def setup_ui(self):
        """Initialize the user interface components and layout."""
        main_frame = tk.Frame(self.root, bd=2, relief="groove", bg="white")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        title_label = tk.Label(main_frame, text="Pull-Up Analyzer", font=("Helvetica", 24, "bold"), bg="white")
        title_label.pack(pady=5)

        desc_label = tk.Label(main_frame, 
                               text="Pilih sumber video untuk menganalisis bentuk pull-up Anda", 
                               font=("Helvetica", 12), wraplength=600, bg="white")
        desc_label.pack(pady=5)

        self.dynamic_buttons_container = tk.Frame(main_frame, bd=0, bg="white")
        self.dynamic_buttons_container.pack(pady=10)

        self.source_buttons_frame = tk.Frame(self.dynamic_buttons_container, bd=2, relief="solid", bg="lightgray")
        self.source_buttons_frame.pack(fill=tk.X, expand=True) 
        
        self.camera_btn = tk.Button(self.source_buttons_frame, text="Gunakan Kamera", font=("Helvetica", 14), 
                                     command=self.start_camera_analysis, width=20, height=2, bd=2, relief="raised", bg="lightblue")
        self.camera_btn.pack(side=tk.LEFT, padx=10, pady=5) 
        
        self.video_btn = tk.Button(self.source_buttons_frame, text="Unggah Video", font=("Helvetica", 14), 
                                    command=self.upload_video, width=20, height=2, bd=2, relief="raised", bg="lightgreen")
        self.video_btn.pack(side=tk.LEFT, padx=10, pady=5) 

        self.control_buttons_frame = tk.Frame(self.dynamic_buttons_container, bd=2, relief="solid", bg="pink")
        self.control_buttons_frame.pack(fill=tk.X, expand=True) 
        
        self.pause_btn = tk.Button(self.control_buttons_frame, text="Jeda", font=("Helvetica", 12), 
                                     command=self.toggle_pause, state=tk.DISABLED, bd=2, relief="raised", bg="orange")
        self.pause_btn.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True) 
        
        self.stop_btn = tk.Button(self.control_buttons_frame, text="Stop", font=("Helvetica", 12), 
                                  command=self.stop_analysis, state=tk.DISABLED, bd=2, relief="raised", bg="red", fg="white")
        self.stop_btn.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True) 
        
        self.finish_btn = tk.Button(self.control_buttons_frame, text="Hasil", font=("Helvetica", 12), 
                                     command=self.show_report, state=tk.DISABLED, 
                                     bg="#4CAF50", fg="white", bd=2, relief="raised")
        self.finish_btn.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True) 

        # Add the Close button
        self.close_btn = tk.Button(self.control_buttons_frame, text="Tutup Program", font=("Helvetica", 12),
                                   command=self.root.destroy, bg="gray", fg="white", bd=2, relief="raised")
        self.close_btn.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)

        self.control_buttons_frame.lower() 

        self.video_canvas = tk.Canvas(main_frame, width=640, height=480, bg="black", bd=2, relief="sunken")
        self.video_canvas.pack(pady=10)
        
        self.blank_image = np.zeros((480, 640, 3), dtype=np.uint8)
        self.blank_photo = ImageTk.PhotoImage(Image.fromarray(self.blank_image))
        self.video_canvas.create_image(0, 0, anchor=tk.NW, image=self.blank_photo)


    def reset_analysis(self):
        """Reset all analysis-related variables to their initial state."""
        print("Mereset variabel analisis.")
        self.counter = 0
        self.stage = "down"
        self.correct_count = 0
        self.min_angle_frame = 180
        self.max_angle_frame = 0
        self.last_rep_time = 0.0
        self.feedback = "Mulai latihan pull-up Anda"
        self.current_angle_display = 0
        self.current_keypoints = None
        self.peak_angle_at_rep = None
        self.last_counted_rep = 0 
        self.all_incorrect_reasons = []

    def start_camera_analysis(self):
        """Start analysis using webcam."""
        print("Memulai analisis kamera...")
        self.reset_analysis()
        self.analyzing = True
        self.paused = False
        
        self.toggle_controls(True) 
        print("Thread analisis kamera dimulai.")
        self.cap = cv2.VideoCapture(0) 
        if not self.cap.isOpened():
            messagebox.showerror("Kesalahan Kamera", "Tidak dapat membuka kamera. Harap periksa koneksi atau izin.")
            self.analyzing = False
            self.toggle_controls(False)
            return

        threading.Thread(target=self.analyze_loop, args=(self.cap,), daemon=True).start()
    
    def upload_video(self):
        """Upload and analyze a video file."""
        print("Mengunggah video...")
        file_path = filedialog.askopenfilename(
            title="Pilih Video Pull-Up",
            filetypes=[("File Video", "*.mp4 *.avi *.mov"), ("Semua File", "*.*")]
        )
        
        if file_path:
            self.reset_analysis()
            self.analyzing = True
            self.paused = False
            
            self.toggle_controls(True) 
            print(f"Menganalisis video: {file_path}")
            self.cap = cv2.VideoCapture(file_path) 
            if not self.cap.isOpened():
                messagebox.showerror("Kesalahan Video", f"Tidak dapat membuka file video: {file_path}")
                self.analyzing = False
                self.toggle_controls(False)
                return

            threading.Thread(target=self.analyze_loop, args=(self.cap,), daemon=True).start()
        else:
            print("Pengunggahan video dibatalkan.")
    
    def analyze_loop(self, cap):
        """Main loop for analyzing frames from camera or video."""
        start_time = time.time()
        
        while self.analyzing and cap.isOpened():
            if self.paused:
                time.sleep(0.1)
                continue
                
            ret, frame = cap.read()
            if not ret:
                print("Akhir aliran video atau kesalahan membaca frame. Menghentikan analisis.")
                break
                
            current_time = time.time() - start_time
            
            analyzed_frame, new_counter, new_stage, current_angle, \
            new_min_angle_frame, new_max_angle_frame, new_last_rep_time, \
            new_feedback, peak_angle_for_form, current_keypoints_for_form = self.process_frame_logic(frame, current_time)

            self.stage = new_stage
            self.current_angle_display = current_angle
            self.min_angle_frame = new_min_angle_frame
            self.max_angle_frame = new_max_angle_frame
            self.last_rep_time = new_last_rep_time
            self.feedback = new_feedback 
            self.current_keypoints = current_keypoints_for_form 
            self.peak_angle_at_rep = peak_angle_for_form 

            if new_counter > self.last_counted_rep:
                self.last_counted_rep = new_counter 
                if self.peak_angle_at_rep is not None and self.current_keypoints is not None:
                    is_correct_form, reasons = check_form(self.current_keypoints, self.peak_angle_at_rep)
                    if is_correct_form:
                        self.correct_count += 1
                        self.feedback += " (Bentuk Benar!)"
                    else:
                        self.feedback += " (Bentuk Salah!)"
                        self.all_incorrect_reasons.extend(reasons) 
                        if reasons:
                            self.feedback += " - " + ", ".join(reasons)
                else:
                    self.feedback += " (Pengecekan bentuk dilewati: Sudut puncak atau titik kunci hilang)"
                
            self.counter = new_counter 

            self.display_frame(analyzed_frame)
            
        cap.release()
        print("Loop analisis selesai.")
        self.root.after(0, self.finish_analysis)
    
    def finish_analysis(self):
        """Handle analysis completion or manual stop."""
        print("finish_analysis dipanggil.")
        self.analyzing = False 
        self.toggle_controls(False) 
        self.video_canvas.create_image(0, 0, anchor=tk.NW, image=self.blank_photo)
        messagebox.showinfo("Analisis Selesai", 
                             f"Analisis selesai.\nTotal Pull-Ups: {self.counter}\nBentuk Benar: {self.correct_count}\nBentuk Salah: {self.counter - self.correct_count}.\nKlik Hasil untuk laporan terperinci.")

    def process_frame_logic(self, frame, current_time):
        """
        Memproses satu frame: deteksi pose, gambar landmark, analisis pull-up.
        Mengembalikan frame yang sudah diproses, dan semua variabel analisis yang diperbarui.
        """
        image, results = detect_pose(frame, self.pose) 

        current_angle = 0 
        keypoints = None
        current_feedback_color = (255, 255, 0) 
        peak_up_angle = None 

        if results.pose_landmarks:
            image = draw_landmarks(image, results)
            h, w = image.shape[:2]
            keypoints = get_keypoints(results, w, h)
            
            if keypoints: 
                cv2.circle(image, (int(keypoints['shoulder_left'][0]), int(keypoints['shoulder_left'][1])), 5, (0, 0, 255), cv2.FILLED)
                cv2.circle(image, (int(keypoints['elbow_left'][0]), int(keypoints['elbow_left'][1])), 5, (0, 0, 255), cv2.FILLED)
                cv2.circle(image, (int(keypoints['hip_left'][0]), int(keypoints['hip_left'][1])), 5, (0, 0, 255), cv2.FILLED)
                cv2.circle(image, (int(keypoints['shoulder_right'][0]), int(keypoints['shoulder_right'][1])), 5, (0, 0, 255), cv2.FILLED)
                cv2.circle(image, (int(keypoints['elbow_right'][0]), int(keypoints['elbow_right'][1])), 5, (0, 0, 255), cv2.FILLED)
                cv2.circle(image, (int(keypoints['hip_right'][0]), int(keypoints['hip_right'][1])), 5, (0, 0, 255), cv2.FILLED)
                cv2.circle(image, (int(keypoints['nose'][0]), int(keypoints['nose'][1])), 5, (255, 0, 255), cv2.FILLED)
                
                (new_counter, new_stage, angle_calc, 
                 new_min_angle_frame, new_max_angle_frame, 
                 new_last_rep_time, new_feedback, peak_up_angle) = analyze_pullup(
                    keypoints, self.counter, self.stage, 
                    self.min_angle_frame, self.max_angle_frame, 
                    self.last_rep_time, current_time, 
                    self.feedback
                )
                current_angle = angle_calc 

                cv2.putText(image, f'Pull-Ups: {new_counter}', (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(image, f'Tahap: {new_stage if new_stage else "N/A"}', (10, 70), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(image, f'Sudut: {int(angle_calc)}°', (10, 110), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                
                if "Bentuk Benar!" in self.feedback:
                    current_feedback_color = (0, 255, 0) 
                elif "Bentuk Salah!" in self.feedback:
                    current_feedback_color = (0, 0, 255) 
                else:
                    current_feedback_color = (255, 255, 0) 

                cv2.putText(image, f'Bentuk: {self.correct_count}/{new_counter}', (10, 150), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, current_feedback_color, 2, cv2.LINE_AA)
                
                y_offset = 190
                for line in self.feedback.split(' - '):
                    cv2.putText(image, line, (10, y_offset), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, current_feedback_color, 2, cv2.LINE_AA)
                    y_offset += 30 

                return image, new_counter, new_stage, current_angle, \
                       new_min_angle_frame, new_max_angle_frame, new_last_rep_time, new_feedback, peak_up_angle, keypoints
            else: 
                cv2.putText(image, 'Sesuaikan kamera: Titik kunci tubuh tidak terdeteksi', (10, image.shape[0] - 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                return image, self.counter, self.stage, 0, self.min_angle_frame, self.max_angle_frame, \
                       self.last_rep_time, "Sesuaikan kamera: Titik kunci tubuh tidak terdeteksi", None, None
        else: 
            cv2.putText(image, 'Tidak ada pose terdeteksi', (10, image.shape[0] - 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            return image, self.counter, self.stage, 0, self.min_angle_frame, self.max_angle_frame, \
                   self.last_rep_time, "Tidak ada pose terdeteksi", None, None
            
    def display_frame(self, frame):
        """Display the analyzed frame on the GUI canvas."""
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        img = img.resize((self.video_canvas.winfo_width(), self.video_canvas.winfo_height()), Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        
        self.video_canvas.imgtk = imgtk
        self.video_canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
    
    def toggle_pause(self):
        """Pause or resume the analysis."""
        self.paused = not self.paused
        self.pause_btn.config(text="Lanjutkan" if self.paused else "Jeda")
        print(f"Analisis {'dijeda' if self.paused else 'dilanjutkan'}.")
    
    def stop_analysis(self):
        """Stop the analysis process."""
        print("Tombol Stop ditekan.")
        self.analyzing = False
    
    def show_report(self):
        """Show the analysis results report in a new window."""
        print("Menampilkan laporan...")
        report = generate_report(self.counter, self.correct_count, self.all_incorrect_reasons)
        
        report_window = tk.Toplevel(self.root)
        report_window.title("Laporan Hasil Pull-Up")
        report_window.geometry("600x600")
        report_window.resizable(False, False)
        
        main_frame = tk.Frame(report_window, padx=20, pady=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(main_frame, text="Hasil Latihan", font=("Helvetica", 18, "bold")).pack(pady=10)
        
        result_frame = tk.Frame(main_frame)
        result_frame.pack(fill=tk.X, pady=10)
        
        tk.Label(result_frame, text=f"Total Pull-Ups: {report['total_pullups']}", 
                 font=("Helvetica", 14)).pack(anchor=tk.W)
        tk.Label(result_frame, text=f"Bentuk Benar: {report['correct_count']}", 
                 font=("Helvetica", 14), fg="green").pack(anchor=tk.W)
        tk.Label(result_frame, text=f"Bentuk Salah: {report['incorrect_count']}", 
                 font=("Helvetica", 14), fg="red").pack(anchor=tk.W)
        tk.Label(result_frame, text=f"Akurasi: {report['accuracy']:.1f}%", 
                 font=("Helvetica", 14)).pack(anchor=tk.W)
        
        tk.Label(main_frame, text="Rekomendasi:", font=("Helvetica", 14, "bold")).pack(anchor=tk.W, pady=10)
        
        recommendations_text = tk.Text(main_frame, font=("Helvetica", 12), wrap=tk.WORD, 
                                       height=10, relief=tk.FLAT, bd=0, bg=main_frame["bg"])
        recommendations_text.pack(fill=tk.BOTH, expand=True)
        recommendations_text.insert(tk.END, "\n".join(report['recommendations']))
        recommendations_text.config(state=tk.DISABLED)
        
        tk.Button(main_frame, text="Tutup", font=("Helvetica", 12), 
                  command=report_window.destroy).pack(pady=20)
    
    def toggle_controls(self, analyzing):
        """Toggle visibility and state of control buttons vs. source selection buttons."""
        print(f"toggle_controls dipanggil: analyzing={analyzing}, counter={self.counter}")
        
        if analyzing:
            self.source_buttons_frame.lower() 
            self.control_buttons_frame.lift() 
            
            self.pause_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.NORMAL)
            self.finish_btn.config(state=tk.DISABLED) 
            self.close_btn.config(state=tk.NORMAL) 
            print("Tombol kontrol terlihat dan aktif.")
        else:
            self.source_buttons_frame.lift() 
            self.control_buttons_frame.lower() 
            
            self.pause_btn.config(state=tk.DISABLED)
            self.stop_btn.config(state=tk.DISABLED)
            self.finish_btn.config(state=tk.NORMAL if self.counter > 0 else tk.DISABLED) 
            self.close_btn.config(state=tk.NORMAL) 
            print("Tombol sumber terlihat, tombol kontrol tersembunyi dan dinonaktifkan.")

if __name__ == "__main__":
    root = tk.Tk()
    app = PullUpAnalyzerApp(root)
    root.protocol("WM_DELETE_WINDOW", app.stop_analysis)
    root.mainloop()