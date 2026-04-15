"""
=============================================================================
 Module 4: Deepfake Detection — MesoNet + Texture/Frequency Analysis
 Multi-signal deepfake detection combining:
   1. MesoNet (Meso4 CNN) — lightweight neural network for face forgery
   2. Texture analysis — Local Binary Pattern + variance analysis
   3. Frequency domain — DCT spectral analysis for GAN artifacts

 Reference: MesoNet — a Compact Facial Video Forgery Detection Network
            (Afchar et al., 2018)
=============================================================================
"""

import cv2
import numpy as np
import os
import sys
from collections import deque
from threading import Lock

# Add parent directory to path for config import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ── Conditional import for TensorFlow ───────────────────────────────────────
try:
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF warnings
    import tensorflow as tf
    from keras import layers, models, optimizers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[WARNING] TensorFlow not available. Deepfake detection will use fallback.")


def build_meso4_model(input_shape=(256, 256, 3)):
    """
    Build the Meso4 architecture — a lightweight CNN for deepfake detection.

    Architecture:
    - 4 convolutional blocks with BatchNorm and MaxPool
    - Flatten → Dense(16) → Dropout → Dense(1, sigmoid)
    - Total params: ~28,000

    Args:
        input_shape (tuple): Input image dimensions (H, W, C).

    Returns:
        tf.keras.Model: Compiled Meso4 model.
    """
    inputs = layers.Input(shape=input_shape)

    # ── Block 1: 8 filters ──
    x = layers.Conv2D(8, (3, 3), padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), padding='same')(x)

    # ── Block 2: 8 filters ──
    x = layers.Conv2D(8, (5, 5), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), padding='same')(x)

    # ── Block 3: 16 filters ──
    x = layers.Conv2D(16, (5, 5), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), padding='same')(x)

    # ── Block 4: 16 filters ──
    x = layers.Conv2D(16, (5, 5), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(4, 4), padding='same')(x)

    # ── Classifier ──
    x = layers.Flatten()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(16, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)  # 0 = FAKE, 1 = REAL

    model = models.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


class DeepfakeDetector:
    """
    Multi-signal deepfake detection engine.
    Combines three independent detection methods:
      1. MesoNet CNN (if TensorFlow + weights available)
      2. Texture analysis (LBP variance, Laplacian variance)
      3. Frequency domain analysis (DCT spectral features)

    The final confidence is a weighted fusion of all available signals.
    """

    def __init__(self):
        """Initialize the deepfake detector and load pretrained weights."""
        self.input_size = config.DEEPFAKE_INPUT_SIZE
        self.real_threshold = config.DEEPFAKE_REAL_THRESHOLD
        self.suspicious_threshold = config.DEEPFAKE_SUSPICIOUS_THRESHOLD
        self.model = None
        self.model_loaded = False
        self._lock = Lock()
        self.temporal_window = int(config.DEEPFAKE_TEMPORAL_WINDOW)
        self.hist_bins = int(config.DEEPFAKE_HIST_BINS)
        self.temporal_weight = float(config.DEEPFAKE_TEMPORAL_WEIGHT)
        self.marker_weight = float(getattr(config, 'DEEPFAKE_MARKER_WEIGHT', 0.15))
        self._temporal_hist_signatures = deque(maxlen=self.temporal_window)
        self._temporal_hist_distances = deque(maxlen=max(1, self.temporal_window - 1))
        self._marker_scores = deque(maxlen=self.temporal_window)

        if TF_AVAILABLE:
            self.model = build_meso4_model(
                input_shape=(self.input_size[0], self.input_size[1], 3)
            )

            # ── Load pretrained weights if available ──
            weights_path = config.DEEPFAKE_MODEL_PATH
            if os.path.exists(weights_path):
                try:
                    self.model.load_weights(weights_path)
                    # Validate weights are actually loaded properly by running a test prediction
                    # If the model outputs near-identical scores for very different inputs,
                    # the weights are corrupt/incompatible and CNN should be bypassed.
                    test_real = np.ones((1, self.input_size[0], self.input_size[1], 3), dtype=np.float32)
                    test_fake = np.zeros((1, self.input_size[0], self.input_size[1], 3), dtype=np.float32)
                    pred_real = float(self.model.predict(test_real, verbose=0)[0][0])
                    pred_fake = float(self.model.predict(test_fake, verbose=0)[0][0])
                    score_diff = abs(pred_real - pred_fake)
                    if score_diff < 0.05:
                        print(f"[WARNING] MesoNet weights appear miscalibrated (diff={score_diff:.4f}). "
                              f"Disabling CNN — using texture+frequency fallback only.")
                        self.model_loaded = False
                        self.model = None
                    else:
                        self.model_loaded = True
                        print("[INFO] Deepfake Detection: MesoNet weights loaded and validated.")
                except Exception as e:
                    print(f"[WARNING] Could not load MesoNet weights: {e}")
                    print("[INFO] Using texture+frequency analysis (no CNN).")
            else:
                print(f"[INFO] MesoNet weights not found at {weights_path}")
                print("[INFO] Using texture+frequency analysis. Run:")
                print("       python scripts/train_demo_mesonet.py")
        else:
            print("[WARNING] TensorFlow not available. Using texture+frequency analysis.")

    def reset_temporal_state(self):
        """Reset temporal history at the start of a new authentication session."""
        self._temporal_hist_signatures.clear()
        self._temporal_hist_distances.clear()
        self._marker_scores.clear()

    def _hist_signature(self, face_image):
        """
        Build a normalized histogram signature from Y and Cr channels.
        Y captures luminance consistency; Cr adds chroma instability cues.
        """
        resized = cv2.resize(face_image, (128, 128))
        ycrcb = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
        cr = ycrcb[:, :, 1]

        hist_y = cv2.calcHist([y], [0], None, [self.hist_bins], [0, 256]).flatten()
        hist_cr = cv2.calcHist([cr], [0], None, [self.hist_bins], [0, 256]).flatten()

        hist = np.concatenate([hist_y, hist_cr]).astype(np.float64)
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist /= hist_sum
        return hist

    def _temporal_histogram_score(self, face_image):
        """
        Estimate temporal consistency from frame-to-frame histogram drift.

        Deepfakes often show unstable color/illumination distributions over time,
        producing higher mean drift and variance than genuine footage.
        """
        current_sig = self._hist_signature(face_image)

        if len(self._temporal_hist_signatures) > 0:
            prev_sig = self._temporal_hist_signatures[-1]
            # Bhattacharyya distance in [0, 1], lower means more consistent.
            dist = float(cv2.compareHist(
                prev_sig.astype(np.float32),
                current_sig.astype(np.float32),
                cv2.HISTCMP_BHATTACHARYYA
            ))
            self._temporal_hist_distances.append(dist)

        self._temporal_hist_signatures.append(current_sig)

        # Not enough temporal context yet.
        if len(self._temporal_hist_distances) < 4:
            return None

        d = np.array(self._temporal_hist_distances, dtype=np.float64)
        mean_d = float(np.mean(d))
        std_d = float(np.std(d))
        # Jerk: how abruptly drift itself changes.
        jerk = float(np.mean(np.abs(np.diff(d)))) if d.size > 1 else 0.0

        # Empirical mapping: natural videos should have small smooth drift.
        mean_score = float(np.clip(1.0 - (mean_d / 0.22), 0.0, 1.0))
        std_score = float(np.clip(1.0 - (std_d / 0.09), 0.0, 1.0))
        jerk_score = float(np.clip(1.0 - (jerk / 0.10), 0.0, 1.0))

        temporal_score = 0.50 * mean_score + 0.30 * std_score + 0.20 * jerk_score
        return float(np.clip(temporal_score, 0.0, 1.0))

    def _corner_marker_overlay_score(self, frame_image):
        """
        Detect text/logo-like corner overlays that are common in generated clips.

        Returns:
            float: Score 0-1 where higher means cleaner/more natural corners.
        """
        if frame_image is None or frame_image.size == 0:
            return 0.5

        h, w = frame_image.shape[:2]
        corner_ratio = float(getattr(config, 'DEEPFAKE_MARKER_CORNER_RATIO', 0.22))
        corner_h = max(16, int(h * corner_ratio))
        corner_w = max(16, int(w * corner_ratio))

        corners = [
            frame_image[0:corner_h, 0:corner_w],
            frame_image[0:corner_h, max(0, w - corner_w):w],
            frame_image[max(0, h - corner_h):h, 0:corner_w],
            frame_image[max(0, h - corner_h):h, max(0, w - corner_w):w],
        ]

        per_corner_scores = []
        edge_high = float(getattr(config, 'DEEPFAKE_MARKER_EDGE_DENSITY_HIGH', 0.14))

        for patch in corners:
            if patch is None or patch.size == 0:
                continue

            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 90, 180)
            edge_density = float(np.count_nonzero(edges)) / float(edges.size + 1e-6)

            # OTSU separates bright text/logo overlays from background.
            _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            white_ratio = float(np.mean(bw > 0))
            contrast_balance = 1.0 - abs(white_ratio - 0.5) * 2.0

            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            text_like = 0
            patch_area = float(patch.shape[0] * patch.shape[1])
            for cnt in contours[:120]:
                x, y, ww, hh = cv2.boundingRect(cnt)
                area = float(ww * hh)
                if area < 16 or area > patch_area * 0.12:
                    continue
                ratio = float(ww) / float(hh + 1e-6)
                if 1.1 <= ratio <= 14.0 or 0.08 <= ratio <= 0.9:
                    text_like += 1

            text_like_density = min(1.0, text_like / 35.0)
            suspicious = np.clip(
                0.55 * (edge_density / max(edge_high, 1e-6)) +
                0.30 * text_like_density +
                0.15 * (1.0 - contrast_balance),
                0.0,
                1.0
            )
            per_corner_scores.append(1.0 - suspicious)

        if not per_corner_scores:
            return 0.5

        per_corner_scores = sorted(per_corner_scores)
        aggregate = float(np.mean(per_corner_scores[:2])) if len(per_corner_scores) >= 2 else float(per_corner_scores[0])

        self._marker_scores.append(aggregate)
        if len(self._marker_scores) >= 4:
            stable = float(np.mean(list(self._marker_scores)[-4:]))
            aggregate = (0.70 * aggregate) + (0.30 * stable)

        return float(np.clip(aggregate, 0.0, 1.0))

    @staticmethod
    def _apply_strict_rules(signals, confidence_real):
        """Apply strict policy caps to reduce false negatives on deepfakes."""
        if not bool(getattr(config, 'DEEPFAKE_STRICT_RULES_ENABLED', True)):
            return float(confidence_real), []

        temporal = float(signals.get('temporal_histogram', 0.5))
        texture = float(signals.get('texture', 0.5))
        marker = float(signals.get('marker_overlay', 0.5))

        temporal_bad = temporal <= float(getattr(config, 'DEEPFAKE_RULE_TEMPORAL_FAKE_MAX', 0.28))
        texture_bad = texture <= float(getattr(config, 'DEEPFAKE_RULE_TEXTURE_FAKE_MAX', 0.32))
        marker_bad = marker <= float(getattr(config, 'DEEPFAKE_RULE_MARKER_FAKE_MAX', 0.35))

        suspicious_cap = float(getattr(config, 'DEEPFAKE_RULE_FORCE_SUSPICIOUS_MAX', 0.52))
        fake_cap = float(getattr(config, 'DEEPFAKE_RULE_FORCE_FAKE_MAX', 0.34))

        adjusted = float(confidence_real)
        rule_flags = []

        if marker_bad:
            adjusted = min(adjusted, suspicious_cap)
            rule_flags.append('marker_overlay_suspicious')

        if temporal_bad and texture_bad:
            adjusted = min(adjusted, fake_cap)
            rule_flags.append('temporal_texture_inconsistent')
        elif temporal_bad:
            adjusted = min(adjusted, suspicious_cap)
            rule_flags.append('temporal_drift_high')
        elif texture_bad:
            adjusted = min(adjusted, suspicious_cap)
            rule_flags.append('texture_artifacts_detected')

        if marker_bad and (temporal_bad or texture_bad):
            adjusted = min(adjusted, fake_cap)
            if 'marker_temporal_or_texture_combo' not in rule_flags:
                rule_flags.append('marker_temporal_or_texture_combo')

        return float(np.clip(adjusted, 0.0, 1.0)), rule_flags

    def preprocess_face(self, face_image):
        """
        Preprocess a face crop for MesoNet input.

        Args:
            face_image (np.ndarray): Cropped face image (BGR).

        Returns:
            np.ndarray: Preprocessed image ready for model input.
        """
        # Resize to expected input size
        resized = cv2.resize(face_image, self.input_size)

        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Normalize pixel values to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0

        # Add batch dimension
        batch = np.expand_dims(normalized, axis=0)

        return batch

    # ═══════════════════════════════════════════════════════════════════════
    #  SIGNAL 1: MesoNet CNN
    # ═══════════════════════════════════════════════════════════════════════

    def _mesonet_score(self, face_image):
        """
        Get MesoNet CNN prediction.

        Returns:
            float or None: Confidence that face is REAL (0-1), or None if unavailable.
        """
        if self.model is None or not self.model_loaded:
            return None

        preprocessed = self.preprocess_face(face_image)

        with self._lock:
            prediction = self.model.predict(preprocessed, verbose=0)[0][0]

        return float(prediction)

    # ═══════════════════════════════════════════════════════════════════════
    #  SIGNAL 2: Texture Analysis
    # ═══════════════════════════════════════════════════════════════════════

    @staticmethod
    def _texture_score(face_image):
        """
        Analyze face texture for deepfake artifacts using:
        1. Laplacian variance — fake faces often have inconsistent blur
        2. Local Binary Pattern variance — texture consistency check
        3. Edge density analysis — real faces have natural edge distributions

        Returns:
            float: Score 0-1 where higher = more likely REAL.
        """
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128))

        # ── 1. Laplacian Variance (focus/blur consistency) ──
        # Real faces have consistent but moderate Laplacian variance.
        # Fake faces often have regions of unnatural sharpness or blur.
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = laplacian.var()

        # Normalize: typical real face lap_var is 100-800
        # Very low (< 50) = overly smooth (suspicious)
        # Very high (> 1500) = overly sharpened (suspicious)
        if lap_var < 20:
            lap_score = 0.05  # Extremely smooth — strong indicator of GAN/deepfake
        elif lap_var < 40:
            lap_score = 0.25  # Too smooth — likely manipulated
        elif lap_var < 70:
            lap_score = 0.55
        elif lap_var > 2000:
            lap_score = 0.3   # Oversharpened — diffusion artifact
        elif lap_var > 1000:
            lap_score = 0.5
        else:
            # Natural range 70-1000: scale linearly with peak at 300-600
            lap_score = min(1.0, 0.55 + 0.45 * min(1.0, lap_var / 600))

        # ── 2. Local texture consistency (LBP-like analysis) ──
        # Compute local variance in 8x8 blocks
        blocks = []
        block_size = 16
        for i in range(0, 128 - block_size, block_size):
            for j in range(0, 128 - block_size, block_size):
                block = gray[i:i + block_size, j:j + block_size].astype(np.float64)
                blocks.append(block.var())

        if blocks:
            block_vars = np.array(blocks)
            # Coefficient of variation of block variances
            # Real faces should have somewhat consistent texture variance
            cv_var = block_vars.std() / (block_vars.mean() + 1e-6)

            # High CV means inconsistent texture (suspicious)
            if cv_var > 2.0:
                texture_score = 0.4
            elif cv_var > 1.5:
                texture_score = 0.6
            elif cv_var > 1.0:
                texture_score = 0.75
            else:
                texture_score = 0.9
        else:
            texture_score = 0.5

        # ── 3. Edge density ──
        edges = cv2.Canny(gray, 50, 150)
        edge_density = edges.sum() / (128 * 128 * 255)

        # Natural edge density for faces: 0.02-0.15
        if edge_density < 0.01 or edge_density > 0.25:
            edge_score = 0.4  # Abnormal edge distribution
        elif edge_density < 0.02 or edge_density > 0.20:
            edge_score = 0.6
        else:
            edge_score = 0.95

        # Weighted combination
        final_score = 0.4 * lap_score + 0.35 * texture_score + 0.25 * edge_score
        return float(np.clip(final_score, 0.0, 1.0))

    # ═══════════════════════════════════════════════════════════════════════
    #  SIGNAL 3: Frequency Domain Analysis (DCT)
    # ═══════════════════════════════════════════════════════════════════════

    @staticmethod
    def _frequency_score(face_image):
        """
        Analyze face in frequency domain using DCT (Discrete Cosine Transform).
        GAN-generated faces often have characteristic spectral artifacts:
        - Unusual energy concentration in specific frequency bands
        - Missing high-frequency natural noise patterns
        - Periodic spectral peaks from upsampling

        Returns:
            float: Score 0-1 where higher = more likely REAL.
        """
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128)).astype(np.float64)

        # Compute 2D DCT
        dct = cv2.dct(gray)
        dct_log = np.log1p(np.abs(dct))

        # ── Analyze frequency band energy distribution ──
        h, w = dct_log.shape

        # Low frequency (top-left quadrant)
        low_freq = dct_log[:h // 4, :w // 4].mean()

        # Mid frequency
        mid_freq = dct_log[h // 4:h // 2, w // 4:w // 2].mean()

        # High frequency (bottom-right)
        high_freq = dct_log[h // 2:, w // 2:].mean()

        # ── Ratio analysis ──
        # Real faces: gradual energy dropoff from low to high
        # Fake faces: abnormal energy in certain bands, or no high-freq content

        if low_freq > 0:
            mid_ratio = mid_freq / low_freq
            high_ratio = high_freq / low_freq
        else:
            return 0.5  # Can't analyze

        # Natural mid-to-low ratio: 0.3-0.7
        if 0.25 < mid_ratio < 0.8:
            mid_score = 0.95
        elif 0.15 < mid_ratio < 0.9:
            mid_score = 0.55
        else:
            mid_score = 0.3  # Abnormal frequency distribution

        # Natural high-to-low ratio: 0.1-0.4
        # GANs often struggle heavily with high-frequency noise consistency
        if 0.08 < high_ratio < 0.45:
            high_score = 0.95
        elif high_ratio < 0.05:
            high_score = 0.2  # Suspiciously smooth / missing high-freq
        elif high_ratio > 0.55:
            high_score = 0.3  # Too much high-freq noise (diffusion artifacts)
        else:
            high_score = 0.5

        # ── Check for periodic patterns (GAN artifact) ──
        # Look for unusual peaks in the DCT spectrum
        dct_flat = dct_log.flatten()
        dct_sorted = np.sort(dct_flat)[::-1]

        # Ratio of top peaks to median — very high ratio = periodic artifact
        top_peaks = dct_sorted[:20].mean()
        median_val = np.median(dct_flat)
        peak_ratio = top_peaks / (median_val + 1e-6)

        if peak_ratio > 18:
            periodic_score = 0.1  # Extreme periodic artifacts
        elif peak_ratio > 12:
            periodic_score = 0.3
        elif peak_ratio > 8:
            periodic_score = 0.6
        else:
            periodic_score = 0.85

        final_score = 0.40 * mid_score + 0.35 * high_score + 0.25 * periodic_score
        return float(np.clip(final_score, 0.0, 1.0))

    # ═══════════════════════════════════════════════════════════════════════
    #  MAIN ANALYSIS FUNCTION
    # ═══════════════════════════════════════════════════════════════════════

    def analyze_face(self, face_image, frame_image=None):
        """
        Analyze a face image for deepfake manipulation using multi-signal fusion.

        Signal weights:
        - MesoNet CNN:        50% (if available)
        - Texture analysis:   30% (always available)
        - Frequency analysis: 20% (always available)

        If MesoNet is not available, texture and frequency scores are
        re-weighted to 60% and 40% respectively.

        Args:
            face_image (np.ndarray): Cropped face image (BGR).
            frame_image (np.ndarray, optional): Full frame image for corner marker checks.

        Returns:
            dict: Analysis result containing:
                - 'is_real': bool — whether classified as real
                - 'is_suspicious': bool — whether the confidence is borderline
                - 'confidence_real': float — confidence that face is REAL (0-1)
                - 'confidence_fake': float — confidence that face is FAKE (0-1)
                - 'label': str — 'REAL', 'FAKE', or 'SUSPICIOUS'
                - 'signals': dict — individual signal scores
        """
        if face_image is None or face_image.size == 0:
            return {
                'is_real': False, 'is_suspicious': True,
                'confidence_real': 0.0, 'confidence_fake': 1.0,
                'label': 'ERROR', 'signals': {}
            }

        signals = {}

        # ── Signal 1: MesoNet (only used if weights validated on startup) ──
        mesonet_score = self._mesonet_score(face_image)
        if mesonet_score is not None:
            signals['mesonet'] = float(mesonet_score)

        # ── Signal 2: Texture Analysis ──
        texture_score = self._texture_score(face_image)
        signals['texture'] = float(texture_score)

        # ── Signal 3: Frequency (DCT) Analysis ──
        frequency_score = self._frequency_score(face_image)
        signals['frequency'] = float(frequency_score)

        # ── Signal 4: Temporal histogram consistency (video-domain cue) ──
        temporal_score = self._temporal_histogram_score(face_image)
        if temporal_score is not None:
            signals['temporal_histogram'] = float(temporal_score)

        # ── Signal 5: Corner marker/watermark overlays (prefer full frame) ──
        marker_source = frame_image if frame_image is not None else face_image
        marker_score = self._corner_marker_overlay_score(marker_source)
        signals['marker_overlay'] = float(marker_score)

        # ── Weighted Fusion ──
        # Diagnostic showed texture (0.75 real vs 0.54 fake) and frequency
        # (0.54 real vs 0.44 fake) are the only reliably discriminating signals.
        # MesoNet is only included if it passed the startup validation check.
        if mesonet_score is not None:
            confidence_spatial = (
                0.30 * mesonet_score +
                0.40 * texture_score +
                0.30 * frequency_score
            )
        else:
            # Pure math fallback — texture is the dominant signal
            confidence_spatial = (
                0.55 * texture_score +
                0.45 * frequency_score
            )

        # Blend spatial score with temporal-domain score when enough temporal context exists.
        if temporal_score is not None:
            w = float(np.clip(self.temporal_weight, 0.0, 0.5))
            confidence_real = ((1.0 - w) * confidence_spatial) + (w * temporal_score)
        else:
            confidence_real = confidence_spatial

        marker_w = float(np.clip(self.marker_weight, 0.0, 0.4))
        confidence_real = ((1.0 - marker_w) * confidence_real) + (marker_w * marker_score)

        confidence_real, rule_flags = self._apply_strict_rules(signals, confidence_real)

        confidence_fake = 1.0 - confidence_real

        # ── Classification ──
        if confidence_real >= self.real_threshold:
            label = "REAL"
            is_real = True
            is_suspicious = False
        elif confidence_real >= self.suspicious_threshold:
            label = "SUSPICIOUS"
            is_real = False
            is_suspicious = True
        else:
            label = "FAKE"
            is_real = False
            is_suspicious = False

        return {
            'is_real': is_real,
            'is_suspicious': is_suspicious,
            'confidence_real': float(confidence_real),
            'confidence_fake': float(confidence_fake),
            'label': label,
            'signals': signals,
            'rule_flags': rule_flags
        }

    def get_model_summary(self):
        """Return model architecture summary as string."""
        if self.model is not None:
            string_list = []
            self.model.summary(print_fn=lambda x: string_list.append(x))
            return "\n".join(string_list)
        return "Model not available."

    # ═══════════════════════════════════════════════════════════════════════
    #  GRAD-CAM EXPLAINABILITY
    # ═══════════════════════════════════════════════════════════════════════

    def generate_gradcam(self, face_image, layer_name=None):
        """
        Generate a Grad-CAM heatmap showing which regions of the face
        activated the deepfake/real classification.

        Grad-CAM (Gradient-weighted Class Activation Mapping) uses the
        gradients of the prediction flowing into the final convolutional
        layer to produce a localization map highlighting important regions.

        Args:
            face_image (np.ndarray): Cropped face image (BGR).
            layer_name (str): Name of the conv layer to visualize.
                              Defaults to the last conv layer.

        Returns:
            dict: {
                'heatmap': np.ndarray — colored heatmap (BGR, same size as input),
                'overlay': np.ndarray — original image with heatmap overlay,
                'heatmap_b64': str — base64-encoded JPEG of overlay,
                'prediction': float — model prediction (0=fake, 1=real),
                'label': str — 'REAL' or 'FAKE'
            }
            or None if model is not available.
        """
        if not TF_AVAILABLE or self.model is None or not self.model_loaded:
            return None

        import tensorflow as tf

        # Preprocess
        preprocessed = self.preprocess_face(face_image)

        # Find the last convolutional layer if not specified
        if layer_name is None:
            for layer in reversed(self.model.layers):
                if 'conv' in layer.name.lower():
                    layer_name = layer.name
                    break

        if layer_name is None:
            return None

        # Create gradient model
        try:
            grad_model = tf.keras.Model(
                inputs=self.model.input,
                outputs=[
                    self.model.get_layer(layer_name).output,
                    self.model.output
                ]
            )
        except Exception as e:
            print(f"[WARNING] Grad-CAM generation failed: {e}")
            return None

        # Compute gradients
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(preprocessed)
            pred_value = predictions[0][0]

        # Gradients of the prediction w.r.t. the conv layer output
        grads = tape.gradient(pred_value, conv_outputs)

        if grads is None:
            return None

        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight the feature maps by the gradient importance
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # ReLU and normalize
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        # Resize heatmap to match input image
        h, w = face_image.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))

        # Convert to colormap
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
        )

        # Create overlay
        overlay = cv2.addWeighted(face_image, 0.6, heatmap_colored, 0.4, 0)

        # Convert overlay to base64
        _, buffer = cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
        import base64
        heatmap_b64 = base64.b64encode(buffer).decode('utf-8')

        prediction = float(pred_value.numpy())
        label = "REAL" if prediction >= self.real_threshold else "FAKE"

        return {
            'heatmap': heatmap_colored,
            'overlay': overlay,
            'heatmap_b64': heatmap_b64,
            'prediction': prediction,
            'label': label
        }

    def predict_single_image(self, image_path_or_array):
        """
        Predict whether a single image is real or fake.
        Convenience method for the web upload endpoint.
        Automatically runs face detection to crop the face before analysis.

        Args:
            image_path_or_array: File path (str) or BGR numpy array.

        Returns:
            dict: Full analysis result including Grad-CAM if available.
        """
        if isinstance(image_path_or_array, str):
            face_image = cv2.imread(image_path_or_array)
            if face_image is None:
                return {'error': 'Could not read image file.'}
        else:
            face_image = image_path_or_array

        # Automatically detect and crop face to ensure texture/frequency analysis is accurate
        try:
            from ml.face_detector import FaceDetector
            if not hasattr(self, '_face_detector_cache'):
                self._face_detector_cache = FaceDetector()
            
            faces = self._face_detector_cache.detect_faces(face_image)
            if len(faces) > 0:
                # Use the first detected face crop
                processing_face = faces[0]['roi']
            else:
                # Reject images that do not contain any human faces
                return {'error': 'No human face detected in the image. Please upload a clear photo of a face.'}
        except Exception:
            processing_face = face_image

        # Get main analysis on the cropped face
        result = self.analyze_face(processing_face)

        # Add Grad-CAM if model is available
        gradcam = self.generate_gradcam(processing_face)
        if gradcam:
            result['gradcam_b64'] = gradcam['heatmap_b64']
            result['gradcam_label'] = gradcam['label']
            result['gradcam_prediction'] = gradcam['prediction']

        return result


# ── Standalone test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    detector = DeepfakeDetector()
    print(detector.get_model_summary())

    # Test with a random image
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    result = detector.analyze_face(test_img)
    print(f"\nTest result: {result}")

    # Test Grad-CAM
    gradcam = detector.generate_gradcam(test_img)
    if gradcam:
        print(f"Grad-CAM generated: label={gradcam['label']}, pred={gradcam['prediction']:.4f}")
    else:
        print("Grad-CAM not available (model not loaded).")
