"""
=============================================================================
 Module 2: Face Recognition — MediaPipe + Histogram-of-Oriented-Gradients
 Generates face embeddings using a combination approach:
   1. MediaPipe FaceMesh landmarks → geometry-based descriptor
   2. HOG features from the face region → texture-based descriptor
 The combined descriptor is used for identity matching.
 Falls back to face_recognition/dlib if available.
=============================================================================
"""

import os
import sys
import pickle
import cv2
import numpy as np
import platform
from threading import Lock

# Add parent directory to path for config import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ── Try face_recognition (dlib-based) first, fall back to MediaPipe ─────────
FACE_RECOGNITION_AVAILABLE = False
FACE_RECOGNITION_MODELS_AVAILABLE = False

# We must prevent face_recognition from permanently closing sys.stdin if its internal imports fail
_original_close = getattr(sys.stdin, 'close', None)
if _original_close is not None:
    sys.stdin.close = lambda: None

try:
    import face_recognition
    import face_recognition_models  # type: ignore
    FACE_RECOGNITION_AVAILABLE = True
    FACE_RECOGNITION_MODELS_AVAILABLE = True
    print("[INFO] face_recognition library available (dlib)")
except (Exception, SystemExit) as e:
    FACE_RECOGNITION_AVAILABLE = False
    FACE_RECOGNITION_MODELS_AVAILABLE = False
    is_darwin_arm = (sys.platform == 'darwin' and platform.machine().lower() in ('arm64', 'aarch64'))
    if is_darwin_arm and 'No module named' in str(e):
        print(f"[INFO] face_recognition unavailable on this platform, using MediaPipe fallback: {e}")
    else:
        print(f"[WARNING] face_recognition failed to initialize: {e}")
finally:
    if _original_close is not None:
        sys.stdin.close = _original_close

# ── Try MediaPipe as fallback ───────────────────────────────────────────────
MEDIAPIPE_AVAILABLE = False
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
    print("[INFO] MediaPipe available for face recognition fallback.")
except ImportError:
    pass

if not FACE_RECOGNITION_AVAILABLE and not MEDIAPIPE_AVAILABLE:
    print("[WARNING] Neither face_recognition nor MediaPipe available. "
          "Face recognition will use basic mode.")

# ── Optional DeepFace fallback for borderline identity decisions ───────────
DEEPFACE_AVAILABLE = False
try:
    from deepface import DeepFace  # type: ignore
    DEEPFACE_AVAILABLE = True
    print("[INFO] DeepFace available for borderline verification fallback.")
except Exception:
    DEEPFACE_AVAILABLE = False


class FaceRecognizer:
    """
    Face recognition engine.
    Primary: face_recognition library (128-d dlib encodings)
    Secondary: DeepFace embeddings (when dlib is unavailable)
    Fallback: MediaPipe landmarks + HOG descriptor (deterministic)
    """

    def __init__(self, tolerance=None):
        """
        Initialize face recognizer and load existing encodings.

        Args:
            tolerance (float): Maximum distance for a positive match.
                              Lower = stricter. Defaults to config value.
        """
        self.tolerance = tolerance or config.FACE_RECOGNITION_TOLERANCE
        self.known_encodings = {}  # {username: [list of encoding vectors]}
        self.encodings_dir = config.ENCODINGS_DIR
        self.reference_faces_dir = config.REFERENCE_FACES_DIR
        self._lock = Lock()

        self._deepface_embedding_primary = bool(
            not FACE_RECOGNITION_AVAILABLE and
            DEEPFACE_AVAILABLE and
            config.DEEPFACE_ENABLED and
            getattr(config, "DEEPFACE_EMBEDDING_ENABLED", True)
        )

        if self._deepface_embedding_primary:
            print("[INFO] Face Recognition: Using DeepFace embeddings as primary encoding.")

        # ── MediaPipe FaceMesh for fallback recognition ──
        self._face_mesh = None
        if not FACE_RECOGNITION_AVAILABLE and not self._deepface_embedding_primary and MEDIAPIPE_AVAILABLE:
            try:
                self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5
                )
                print("[INFO] Face Recognition: Using MediaPipe + HOG encoding.")
            except Exception as e:
                print(f"[WARNING] MediaPipe face_mesh unavailable for recognition: {e}")
            
            # Use higher tolerance for HOG/MediaPipe encoding (different scale)
            self.tolerance = 0.45

        # Load any previously stored encodings
        self._load_all_encodings()

    def _load_all_encodings(self):
        """Load all stored user encodings from disk."""
        if not os.path.exists(self.encodings_dir):
            os.makedirs(self.encodings_dir, exist_ok=True)
            return

        for fname in os.listdir(self.encodings_dir):
            if fname.endswith(".pkl"):
                username = fname.replace(".pkl", "")
                filepath = os.path.join(self.encodings_dir, fname)
                try:
                    with open(filepath, "rb") as f:
                        self.known_encodings[username] = pickle.load(f)
                    print(f"[INFO] Loaded encodings for user: {username}")
                except Exception as e:
                    print(f"[WARNING] Failed to load encodings for {username}: {e}")

    def _reference_face_path(self, username):
        """Return path of a persisted reference image for DeepFace fallback."""
        safe_username = username.replace("/", "_")
        return os.path.join(self.reference_faces_dir, f"{safe_username}.jpg")

    def _compute_user_threshold(self, username):
        """
        Compute a user-specific verification threshold using an EER-like calibration.

        Goal: reduce false rejects of true users while preserving separation from imposters.
        """
        base = float(self.tolerance)
        if not config.FACE_RECOGNITION_EER_CALIBRATION:
            return base

        user_encs = self.known_encodings.get(username, [])
        if len(user_encs) < 2:
            return base

        genuine_dists = []
        for i in range(len(user_encs)):
            for j in range(i + 1, len(user_encs)):
                if len(user_encs[i]) == len(user_encs[j]):
                    genuine_dists.append(float(np.linalg.norm(user_encs[i] - user_encs[j])))

        if not genuine_dists:
            return base

        imposter_dists = []
        for other_user, other_encs in self.known_encodings.items():
            if other_user == username:
                continue
            for ue in user_encs:
                for oe in other_encs:
                    if len(ue) == len(oe):
                        imposter_dists.append(float(np.linalg.norm(ue - oe)))

        margin = float(config.FACE_RECOGNITION_THRESHOLD_MARGIN)
        frr_percentile = float(config.FACE_RECOGNITION_FRR_PERCENTILE)

        # FRR-oriented threshold from genuine distribution.
        t_frr = float(np.percentile(genuine_dists, frr_percentile)) + margin

        # If we have imposters, pick an EER-like operating point and bias toward low FRR.
        if imposter_dists:
            all_d = np.array(genuine_dists + imposter_dists, dtype=np.float64)
            if all_d.size > 200:
                qs = np.linspace(0.05, 0.95, 60)
                thresholds = np.unique(np.quantile(all_d, qs))
            else:
                thresholds = np.unique(all_d)

            best_t = t_frr
            best_gap = 1.0
            for t in thresholds:
                far = float(np.mean(np.array(imposter_dists) <= t))
                frr = float(np.mean(np.array(genuine_dists) > t))
                gap = abs(far - frr)
                if gap < best_gap:
                    best_gap = gap
                    best_t = float(t)

            calibrated = max(base, best_t, t_frr)
        else:
            calibrated = max(base, t_frr)

        # Safety cap to avoid overly permissive matches.
        return float(min(calibrated, float(config.FACE_RECOGNITION_MAX_THRESHOLD)))

    def _deepface_verify(self, username, probe_face_bgr):
        """
        Verify a probe face against the stored user reference using DeepFace.
        Returns (matched, meta).
        """
        if not (DEEPFACE_AVAILABLE and config.DEEPFACE_ENABLED):
            return False, {"reason": "DeepFace unavailable"}

        ref_path = self._reference_face_path(username)
        if not os.path.exists(ref_path):
            return False, {"reason": "Reference face missing"}

        try:
            result = DeepFace.verify(
                img1_path=probe_face_bgr,
                img2_path=ref_path,
                model_name=config.DEEPFACE_MODEL_NAME,
                detector_backend=config.DEEPFACE_DETECTOR_BACKEND_PRIMARY,
                enforce_detection=False,
                silent=True
            )
        except Exception:
            try:
                result = DeepFace.verify(
                    img1_path=probe_face_bgr,
                    img2_path=ref_path,
                    model_name=config.DEEPFACE_MODEL_NAME,
                    detector_backend=config.DEEPFACE_DETECTOR_BACKEND_FALLBACK,
                    enforce_detection=False,
                    silent=True
                )
            except Exception as e:
                return False, {"reason": f"DeepFace verify failed: {e}"}

        return bool(result.get("verified", False)), {
            "distance": float(result.get("distance", 1.0)),
            "threshold": float(result.get("threshold", 1.0)),
            "model": config.DEEPFACE_MODEL_NAME
        }

    def generate_encoding(self, face_image):
        """
        Generate a face encoding from a cropped face image.

        Uses face_recognition/dlib if available, otherwise falls back
        to MediaPipe landmarks + HOG features.

        Args:
            face_image (np.ndarray): Cropped face image (BGR format).

        Returns:
            np.ndarray or None: Encoding vector, or None if failed.
        """
        if face_image is None or face_image.size == 0:
            return None

        # ── Primary: dlib/face_recognition ──
        if FACE_RECOGNITION_AVAILABLE:
            rgb_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(
                rgb_image,
                num_jitters=config.FACE_RECOGNITION_NUM_JITTERS
            )
            if len(encodings) > 0:
                return encodings[0]
            return None

        # ── Secondary: DeepFace embeddings ──
        if self._deepface_embedding_primary:
            deepface_encoding = self._generate_deepface_encoding(face_image)
            if deepface_encoding is not None:
                return deepface_encoding

        # ── Fallback: MediaPipe landmarks + HOG descriptor ──
        return self._generate_mediapipe_encoding(face_image)

    def _generate_deepface_encoding(self, face_image):
        """Generate a normalized embedding using DeepFace.represent."""
        if not (DEEPFACE_AVAILABLE and config.DEEPFACE_ENABLED):
            return None

        try:
            reps = DeepFace.represent(
                img_path=face_image,
                model_name=config.DEEPFACE_MODEL_NAME,
                detector_backend=config.DEEPFACE_DETECTOR_BACKEND_PRIMARY,
                enforce_detection=False,
                align=True,
                normalization="base",
                silent=True
            )
        except Exception:
            try:
                reps = DeepFace.represent(
                    img_path=face_image,
                    model_name=config.DEEPFACE_MODEL_NAME,
                    detector_backend=config.DEEPFACE_DETECTOR_BACKEND_FALLBACK,
                    enforce_detection=False,
                    align=True,
                    normalization="base",
                    silent=True
                )
            except Exception:
                return None

        if isinstance(reps, list) and reps:
            emb = reps[0].get("embedding") if isinstance(reps[0], dict) else None
        elif isinstance(reps, dict):
            emb = reps.get("embedding")
        else:
            emb = None

        if emb is None:
            return None

        vec = np.asarray(emb, dtype=np.float64)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def _collect_matching_distances(self, username, encoding):
        """Collect distances only for stored encodings with matching dimensions."""
        distances = []
        for stored in self.known_encodings[username]:
            if len(encoding) == len(stored):
                distances.append(np.linalg.norm(encoding - stored))
        return distances

    def _generate_mediapipe_encoding(self, face_image):
        """
        Generate a deterministic face encoding using:
        1. MediaPipe FaceMesh landmark geometry (inter-landmark distances) if available
        2. HOG (Histogram of Oriented Gradients) from the face region

        Returns a combined 196-d vector that is consistent for the same face.
        """
        # Resize to standard size for consistency
        face_resized = cv2.resize(face_image, (128, 128))
        rgb_face = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)

        if self._face_mesh is None:
            # FALLBACK FOR PYTHON 3.13: Use HOG-only encoding if MediaPipe fails.
            hog_desc = self._hog_encoding(face_resized, size=196)
            return hog_desc

        # ── 1. Get MediaPipe landmarks ──
        with self._lock:
            results = self._face_mesh.process(rgb_face)

        if not results or not results.multi_face_landmarks:
            # If no face mesh detected, use HOG only
            return self._hog_encoding(face_resized, size=196)

        landmarks = results.multi_face_landmarks[0]
        coords = np.array([(lm.x, lm.y, lm.z) for lm in landmarks.landmark])

        # ── 2. Geometry descriptor: normalized inter-landmark distances ──
        # Use key points: eyes, nose, mouth, jawline (68 key indices)
        key_indices = [
            1, 4, 5, 6, 10, 33, 46, 52, 53, 54, 55, 56, 57, 58, 61,
            67, 93, 103, 104, 105, 132, 133, 136, 145, 153, 155, 157,
            158, 159, 160, 161, 162, 163, 168, 173, 188, 196, 197, 234,
            263, 276, 282, 283, 284, 285, 286, 287, 288, 291, 297, 323,
            332, 333, 334, 361, 362, 365, 373, 380, 382, 384, 385, 386,
            387, 388, 389, 390, 397, 454
        ]

        # Compute pairwise distances between subset of key points
        key_points = coords[key_indices[:32]]  # Use 32 key points
        dists = []
        for i in range(len(key_points)):
            for j in range(i + 1, min(i + 4, len(key_points))):
                d = np.linalg.norm(key_points[i] - key_points[j])
                dists.append(d)

        # Normalize by face size (distance between outer eye corners)
        face_width = np.linalg.norm(coords[33] - coords[263])
        if face_width > 0:
            dists = [d / face_width for d in dists]

        geometry_desc = np.array(dists[:96], dtype=np.float64)
        # Pad if needed
        if len(geometry_desc) < 96:
            geometry_desc = np.pad(geometry_desc, (0, 96 - len(geometry_desc)))

        # ── 3. HOG descriptor from face ──
        hog_desc = self._hog_encoding(face_resized, size=100)

        # ── 4. Combine into single vector ──
        combined = np.concatenate([geometry_desc, hog_desc])

        # L2 normalize the combined descriptor
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm

        return combined

    def _hog_encoding(self, face_image, size=196):
        """
        Generate HOG-based encoding from face image.
        This is deterministic — same face, same lighting → same descriptor.
        """
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64))

        # Apply histogram equalization for lighting invariance
        gray = cv2.equalizeHist(gray)

        # Compute HOG descriptor using OpenCV
        # We use a coarse grid (32x32 blocks, 16x16 cells) to provide shift-invariant
        # spatial robustness, preventing small facial movements from ruining the match.
        win_size = (64, 64)
        block_size = (32, 32)
        block_stride = (16, 16)
        cell_size = (16, 16)
        nbins = 9

        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
        descriptor = hog.compute(gray)

        if descriptor is None:
            return np.zeros(size, dtype=np.float64)

        descriptor = descriptor.flatten()

        # Without reduction, we get much more discriminative power.
        # But if the caller explicitly requires a specific small size padding/truncating:
        # We will just return the full descriptor here to preserve spatial information,
        # unless size is provided just as a suggestion. (We will return full descriptor mostly).
        
        # If we need a specific size and length > size, we can take the first 'size' elements
        # or just return the whole thing. The downstream logic can handle any consistent length.
        # So we ignore the 'size' reduction to preserve HOG fidelity.

        # L2 normalize
        norm = np.linalg.norm(descriptor)
        if norm > 0:
            descriptor = descriptor / norm

        return descriptor.astype(np.float64)

    def register_user(self, username, face_images):
        """
        Register a new user by capturing multiple face encodings.

        Args:
            username (str): Unique username/identifier.
            face_images (list): List of cropped face images (BGR).

        Returns:
            dict: Registration result with status and encoding count.
        """
        encodings = []
        for img in face_images:
            encoding = self.generate_encoding(img)
            if encoding is not None:
                encodings.append(encoding)

        if len(encodings) == 0:
            return {
                "success": False,
                "message": "Could not generate any face encodings.",
                "num_encodings": 0
            }

        # Store encodings in memory
        self.known_encodings[username] = encodings

        # Persist to disk
        filepath = os.path.join(self.encodings_dir, f"{username}.pkl")
        with open(filepath, "wb") as f:
            pickle.dump(encodings, f)

        # Persist a clean reference image for optional DeepFace fallback.
        ref_path = self._reference_face_path(username)
        try:
            cv2.imwrite(ref_path, face_images[0])
        except Exception as e:
            print(f"[WARNING] Could not write reference face for '{username}': {e}")

        mode = "dlib" if FACE_RECOGNITION_AVAILABLE else "MediaPipe+HOG"
        print(f"[INFO] Registered user '{username}' with {len(encodings)} encodings ({mode}).")
        return {
            "success": True,
            "message": f"Registered with {len(encodings)} face encodings.",
            "num_encodings": len(encodings)
        }

    def recognize_face(self, face_image):
        """
        Identify a face by comparing against all stored encodings.

        Args:
            face_image (np.ndarray): Cropped face image (BGR).

        Returns:
            dict: Recognition result.
        """
        encoding = self.generate_encoding(face_image)
        if encoding is None:
            return {
                "matched": False,
                "username": "Unknown",
                "distance": 1.0,
                "confidence": 0.0
            }

        best_match = None
        best_distance = float('inf')

        for username, stored_encodings in self.known_encodings.items():
            for stored_enc in stored_encodings:
                # Ensure same dimension before comparing
                if len(encoding) != len(stored_enc):
                    continue
                distance = np.linalg.norm(encoding - stored_enc)
                if distance < best_distance:
                    best_distance = distance
                    best_match = username

        if best_distance <= self.tolerance and best_match is not None:
            return {
                "matched": True,
                "username": best_match,
                "distance": float(best_distance),
                "confidence": float(max(0, 1.0 - best_distance))
            }
        else:
            return {
                "matched": False,
                "username": "Unknown",
                "distance": float(best_distance),
                "confidence": float(max(0, 1.0 - best_distance))
            }

    def verify_user(self, username, face_image):
        """
        Verify that a face belongs to a specific known user (1:1 matching).

        Args:
            username (str): The claimed identity to verify against.
            face_image (np.ndarray): Cropped face image (BGR).

        Returns:
            dict: Verification result with 'matched', 'distance', 'confidence'.
        """
        if username not in self.known_encodings:
            return {
                "matched": False,
                "distance": 1.0,
                "confidence": 0.0,
                "message": f"User '{username}' not registered."
            }

        encoding = self.generate_encoding(face_image)
        if encoding is None:
            return {
                "matched": False,
                "distance": 1.0,
                "confidence": 0.0,
                "message": "Could not generate face encoding."
            }

        # Compare against this user's stored encodings only
        distances = self._collect_matching_distances(username, encoding)
        method = "native"

        # Backward compatibility: if old registrations use legacy embedding dimensions,
        # retry once with MediaPipe/HOG encoding.
        if not distances and self._deepface_embedding_primary:
            legacy_encoding = self._generate_mediapipe_encoding(face_image)
            if legacy_encoding is not None:
                legacy_distances = self._collect_matching_distances(username, legacy_encoding)
                if legacy_distances:
                    encoding = legacy_encoding
                    distances = legacy_distances
                    method = "legacy-dimension-fallback"

        if not distances:
            return {
                "matched": False,
                "distance": 1.0,
                "confidence": 0.0,
                "message": "Encoding dimension mismatch. Re-register user for current embedding mode."
            }

        distances_np = np.array(distances, dtype=np.float64)
        min_distance = float(np.min(distances_np))
        threshold = float(self._compute_user_threshold(username))

        within_threshold = distances_np <= threshold
        match_count = int(np.sum(within_threshold))
        total_refs = len(distances)

        # Require a stable match across multiple stored references, not just one best sample.
        required_matches = max(1, int(np.ceil(total_refs * float(config.FACE_RECOGNITION_MIN_MATCH_RATIO))))
        if total_refs >= 3:
            required_matches = max(required_matches, 2)

        distance_ok = min_distance <= threshold
        consistency_ok = match_count >= required_matches

        distance_conf = max(0.0, 1.0 - (min_distance / (threshold + 1e-6)))
        consistency_conf = match_count / max(total_refs, 1)
        confidence = (0.7 * distance_conf) + (0.3 * consistency_conf)

        matched = (
            distance_ok and
            consistency_ok and
            confidence >= float(config.FACE_RECOGNITION_MIN_CONFIDENCE)
        )
        deepface_meta = None

        # Borderline zone: run DeepFace as a second opinion to reduce false rejects.
        if (not matched and DEEPFACE_AVAILABLE and config.DEEPFACE_ENABLED and
                distance_ok and
                match_count >= max(1, required_matches - 1) and
                min_distance <= threshold + float(config.FACE_RECOGNITION_DECISION_MARGIN)):
            deepface_matched, deepface_meta = self._deepface_verify(username, face_image)
            deepface_distance = float((deepface_meta or {}).get("distance", 1.0))
            deepface_threshold = float((deepface_meta or {}).get("threshold", 1.0))
            strict_factor = float(config.FACE_RECOGNITION_DEEPFACE_STRICT_FACTOR)
            if deepface_matched and deepface_distance <= (deepface_threshold * strict_factor):
                matched = True
                method = "deepface-fallback"
                confidence = max(confidence, 0.6)

        # Backfill missing reference image for old registrations.
        if matched:
            ref_path = self._reference_face_path(username)
            if not os.path.exists(ref_path):
                try:
                    cv2.imwrite(ref_path, face_image)
                except Exception:
                    pass

        return {
            "matched": matched,
            "username": username,
            "distance": float(min_distance),
            "threshold": float(threshold),
            "confidence": float(confidence),
            "method": method,
            "match_count": match_count,
            "required_matches": required_matches,
            "match_ratio": float(consistency_conf),
            "deepface": deepface_meta,
            "message": "Match!" if matched else "No match."
        }

    def get_registered_users(self):
        """Return list of all registered usernames."""
        return list(self.known_encodings.keys())

    def delete_user(self, username):
        """Delete a user's encodings from memory and disk."""
        if username in self.known_encodings:
            del self.known_encodings[username]
            filepath = os.path.join(self.encodings_dir, f"{username}.pkl")
            if os.path.exists(filepath):
                os.remove(filepath)
            print(f"[INFO] Deleted user '{username}'.")
            return True
        return False


# ── Standalone test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    recognizer = FaceRecognizer()
    print(f"[INFO] Registered users: {recognizer.get_registered_users()}")
    print(f"[INFO] Using dlib: {FACE_RECOGNITION_AVAILABLE}")
    print(f"[INFO] Using MediaPipe: {MEDIAPIPE_AVAILABLE}")
