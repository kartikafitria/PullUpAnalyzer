import cv2
import numpy as np
import mediapipe as mp
import math
from typing import Dict, Tuple, Optional, List

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

MIN_ANGLE_FOR_DOWN = 160 
MAX_ANGLE_FOR_UP = 90     
MIN_ANGLE_CHANGE = 40     
REP_COOLDOWN = 1.0        

def calculate_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Calculate angle between three points (b as vertex)"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    return angle if angle <= 180 else 360 - angle

def detect_pose(image, pose):
    """Detect pose and draw landmarks"""
    image.flags.writeable = False
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
    results = pose.process(image)
    
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) 
    
    return image, results

def draw_landmarks(image, results):
    """Draw pose landmarks on image"""
    mp_drawing.draw_landmarks(
        image, 
        results.pose_landmarks, 
        mp_pose.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
        mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
    )
    return image

def get_keypoints(results, image_width, image_height) -> Optional[Dict]:
    """Extract important keypoint coordinates"""
    if not results.pose_landmarks:
        return None
    
    landmarks = results.pose_landmarks.landmark 
    
    try:
        return {
            'shoulder_left': (landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * image_width,
                              landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * image_height),
            'shoulder_right': (landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * image_width,
                               landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * image_height),
            'elbow_left': (landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x * image_width,
                           landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y * image_height),
            'elbow_right': (landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x * image_width,
                            landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y * image_height),
            'hip_left': (landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x * image_width,
                         landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y * image_height),
            'hip_right': (landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x * image_width,
                           landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y * image_height),
            'nose': (landmarks[mp_pose.PoseLandmark.NOSE.value].x * image_width,
                     landmarks[mp_pose.PoseLandmark.NOSE.value].y * image_height),
            'wrist_left': (landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x * image_width,
                           landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y * image_height),
            'wrist_right': (landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x * image_width,
                            landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y * image_height),
            'left_ear': (landmarks[mp_pose.PoseLandmark.LEFT_EAR.value].x * image_width,
                         landmarks[mp_pose.PoseLandmark.LEFT_EAR.value].y * image_height),
            'right_ear': (landmarks[mp_pose.PoseLandmark.RIGHT_EAR.value].x * image_width,
                          landmarks[mp_pose.PoseLandmark.RIGHT_EAR.value].y * image_height)
        }
    except Exception as e:
        missing_landmarks = []
        lm_names = {lm.value: lm.name for lm in mp_pose.PoseLandmark}
        for i, lm in enumerate(landmarks):
            if hasattr(lm, 'visibility') and lm.visibility < 0.5: 
                missing_landmarks.append(lm_names.get(i, f"LM_{i}"))
        
        print(f"Error extracting keypoints: {e}. Potentially missing/low visibility landmarks: {missing_landmarks if missing_landmarks else 'None'}")
        return None

def analyze_pullup(keypoints: Dict, counter: int, stage: str, min_angle_frame: float, 
                   max_angle_frame: float, last_rep_time: float, current_time: float, 
                   feedback: str) -> Tuple[int, str, float, float, float, float, str, Optional[float]]:
    """Analyze pull-up movement with improved logic"""
    if keypoints is None:
        return counter, stage, 0, min_angle_frame, max_angle_frame, last_rep_time, "Tidak ada pose tubuh terdeteksi", None
    
    left_elbow_angle = calculate_angle(
        keypoints['shoulder_left'],
        keypoints['elbow_left'],
        keypoints['wrist_left']
    )
    
    right_elbow_angle = calculate_angle(
        keypoints['shoulder_right'],
        keypoints['elbow_right'],
        keypoints['wrist_right']
    )
    
    angle = (left_elbow_angle + right_elbow_angle) / 2
    
    min_angle_frame = min(min_angle_frame, angle)
    max_angle_frame = max(max_angle_frame, angle)
    
    peak_up_angle = None

    bar_y_estimate = ((keypoints['shoulder_left'][1] + keypoints['shoulder_right'][1]) / 2) - 30
    
    chin_above_bar = False
    if 'nose' in keypoints and 'left_ear' in keypoints and 'right_ear' in keypoints:
        nose_y = keypoints['nose'][1]
        left_ear_y = keypoints['left_ear'][1]
        right_ear_y = keypoints['right_ear'][1]
        
        if nose_y < bar_y_estimate and left_ear_y < bar_y_estimate and right_ear_y < bar_y_estimate:
            chin_above_bar = True

    if angle > MIN_ANGLE_FOR_DOWN: 
        if stage != "down":
            stage = "down"
            feedback = "Posisi bawah (lengan lurus)"
            max_angle_frame = angle  
    
    elif angle < MAX_ANGLE_FOR_UP:  
        if stage == "down": 
            angle_change = max_angle_frame - min_angle_frame
            time_since_last_rep = current_time - last_rep_time
            
            if angle_change > MIN_ANGLE_CHANGE and time_since_last_rep > REP_COOLDOWN:
                counter += 1
                last_rep_time = current_time
                feedback = "Repetisi valid!"
                peak_up_angle = min_angle_frame 
            else:
                feedback = "Gerakan tidak memenuhi kriteria (perubahan sudut tidak cukup atau terlalu cepat)"
        
        stage = "up"
        min_angle_frame = angle  
    
    if stage == "up":
        if chin_above_bar:
            if "Bagus! Dagu di atas palang." not in feedback: 
                feedback += " - Bagus! Dagu di atas palang."
        else:
            if "Angkat dagu Anda lebih tinggi!" not in feedback: 
                feedback += " - Angkat dagu Anda lebih tinggi!"
    
    return counter, stage, angle, min_angle_frame, max_angle_frame, last_rep_time, feedback, peak_up_angle

def check_form(keypoints: Dict, peak_angle: Optional[float]) -> Tuple[bool, List[str]]:
    """
    Validate pull-up form technique.
    Returns boolean (correct/incorrect) and list of reasons if incorrect.
    """
    if keypoints is None:
        return False, ["Tidak ada titik kunci terdeteksi untuk pemeriksaan bentuk."]
    
    if peak_angle is None:
        return False, ["Sudut puncak tidak tersedia untuk pemeriksaan bentuk."]

    form_is_correct = True
    reasons_incorrect = []

    left_elbow_angle = calculate_angle(
        keypoints['shoulder_left'],
        keypoints['elbow_left'],
        keypoints['wrist_left']
    )
    
    right_elbow_angle = calculate_angle(
        keypoints['shoulder_right'],
        keypoints['elbow_right'],
        keypoints['wrist_right']
    )
    
    avg_elbow_angle = (left_elbow_angle + right_elbow_angle) / 2

    if avg_elbow_angle > 100:  
        form_is_correct = False
        reasons_incorrect.append(f"Siku tidak cukup menekuk pada puncak ({avg_elbow_angle:.1f}°). Fokus pada rentang gerak penuh.") 
        
    shoulder_y_avg = (keypoints['shoulder_left'][1] + keypoints['shoulder_right'][1]) / 2
    bar_y_estimate = shoulder_y_avg - 30 
    
    chin_y = keypoints['nose'][1] 
    
    chin_passed = True
    if chin_y > bar_y_estimate: 
        chin_passed = False
    
    if 'left_ear' in keypoints and 'right_ear' in keypoints:
        left_ear_y = keypoints['left_ear'][1]
        right_ear_y = keypoints['right_ear'][1]
        
        if left_ear_y > bar_y_estimate or right_ear_y > bar_y_estimate:
            chin_passed = False

    if not chin_passed:
        form_is_correct = False
        reasons_incorrect.append("Dagu tidak melewati palang dengan jelas. Pastikan rentang gerak penuh.")

    if abs(left_elbow_angle - right_elbow_angle) > 20: 
        form_is_correct = False
        reasons_incorrect.append(f"Tarikan tidak simetris (Kiri:{left_elbow_angle:.1f}° vs Kanan:{right_elbow_angle:.1f}°). Jaga keseimbangan siku.") 

    if not form_is_correct:
        print(f"DEBUG BENTUK SALAH: Alasan: {', '.join(reasons_incorrect)}")

    return form_is_correct, reasons_incorrect

def generate_report(total_pullups: int, correct_count: int, incorrect_reasons: List[str]) -> Dict:
    """Generate workout results report with detailed recommendations."""
    incorrect_count = total_pullups - correct_count
    accuracy = (correct_count / total_pullups * 100) if total_pullups > 0 else 0.0
    
    report = {
        'total_pullups': total_pullups,
        'correct_count': correct_count,
        'incorrect_count': incorrect_count,
        'accuracy': round(accuracy, 2), 
        'recommendations': []
    }
    
    if total_pullups == 0:
        report['recommendations'].append("Tidak ada pull-up terdeteksi. Pastikan rentang gerak penuh dan visibilitas yang baik dalam bingkai.")
    elif total_pullups > 0 and correct_count == 0:
        report['recommendations'].append("Semua repetisi ditandai sebagai bentuk yang salah. Tinjau umpan balik spesifik untuk perbaikan.")
    elif incorrect_count > correct_count and total_pullups > 0:
        report['recommendations'].append("Fokus pada kualitas gerakan daripada kuantitas. Bertujuan untuk bentuk yang sempurna pada setiap repetisi.")
    
    if accuracy < 70 and total_pullups > 0:
        report['recommendations'].append("Pertimbangkan untuk berlatih pull-up yang dibantu (misalnya, resistance band) untuk menguasai rentang gerak penuh.")
    
    if total_pullups > 0 and total_pullups < 5:
        report['recommendations'].append("Awal yang baik! Tingkatkan jumlah repetisi secara bertahap seiring peningkatan kekuatan. Konsistensi adalah kunci.")
    elif total_pullups >= 10 and accuracy >= 80:
        report['recommendations'].append("Kerja bagus! Anda telah mencapai volume dan bentuk yang luar biasa. Teruslah konsisten.")
    elif total_pullups >= 10 and accuracy < 80:
        report['recommendations'].append("Anda melakukan banyak repetisi, tetapi ada ruang untuk perbaikan bentuk. Fokus pada mekanika inti.")

    reason_counts = {}
    for reason in incorrect_reasons:
        if "Siku tidak cukup menekuk" in reason:
            reason_counts["Siku tidak cukup menekuk"] = reason_counts.get("Siku tidak cukup menekuk", 0) + 1
        elif "Dagu tidak melewati palang" in reason:
            reason_counts["Dagu tidak melewati palang"] = reason_counts.get("Dagu tidak melewati palang", 0) + 1
        elif "Tarikan tidak simetris" in reason:
            reason_counts["Tarikan tidak simetris"] = reason_counts.get("Tarikan tidak simetris", 0) + 1
        elif "Tidak ada titik kunci terdeteksi" in reason or "Sudut puncak tidak tersedia" in reason:
            reason_counts["Masalah deteksi"] = reason_counts.get("Masalah deteksi", 0) + 1

    if reason_counts:
        report['recommendations'].append("\nMasalah bentuk umum yang teridentifikasi:")
        for reason, count in reason_counts.items():
            if "Siku tidak cukup menekuk" in reason:
                report['recommendations'].append(f"- {count} repetisi: Siku Anda tidak cukup menekuk di bagian atas. Fokuslah untuk menarik lebih tinggi hingga siku Anda membentuk sudut sekitar 90°.")
            elif "Dagu tidak melewati palang" in reason:
                report['recommendations'].append(f"- {count} repetisi: Dagu Anda tidak sepenuhnya melewati palang. Fokuslah pada tarikan yang lebih kuat dan rentang gerak penuh.")
            elif "Tarikan tidak simetris" in reason:
                report['recommendations'].append(f"- {count} repetisi: Tarikan Anda tidak rata. Cobalah untuk menjaga kedua lengan bekerja secara seimbang.")
            elif "Masalah deteksi" in reason:
                report['recommendations'].append(f"- {count} kejadian: Masalah deteksi. Pastikan seluruh tubuh Anda terlihat jelas dalam bingkai.")

    return report