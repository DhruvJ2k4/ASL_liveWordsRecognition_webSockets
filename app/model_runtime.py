import os
import threading
import numpy as np
from typing import Dict, Any
import tensorflow as tf
from tensorflow.keras.models import load_model

from .config import (
    DIM, FRAMES, CHANNELS, MODEL_PATH, THRESHOLD, USE_DUMMY_MODEL,
    TF_INTER_OP_THREADS, TF_INTRA_OP_THREADS
)
from .labels import LABELS

# TensorFlow has to be set up before any model is loaded
# This prevents memory leaks and crashes

# 1. Limit threading to prevent CPU overload
tf.config.threading.set_inter_op_parallelism_threads(TF_INTER_OP_THREADS)
tf.config.threading.set_intra_op_parallelism_threads(TF_INTRA_OP_THREADS)

# 2. Configure GPU memory growth (if GPU available)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[TF CONFIG] GPU memory growth enabled for {len(gpus)} GPU(s)")
    except RuntimeError as e:
        print(f"[TF CONFIG] GPU memory growth config failed: {e}")
else:
    print("[TF CONFIG] No GPU detected, using CPU")

# 3. Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=all, 1=INFO, 2=WARNING, 3=ERROR

_MODEL_SINGLETON = None

class DummyModel(object):
    def predict(self, x: np.ndarray) -> np.ndarray:
        batch = x.shape[0]
        logits = np.zeros((batch, len(LABELS)), dtype="float32")
        logits[:, 10] = 0.9
        return logits

def load_runtime_model():
    global _MODEL_SINGLETON
    if _MODEL_SINGLETON is not None:
        return _MODEL_SINGLETON

    if USE_DUMMY_MODEL:
        _MODEL_SINGLETON = DummyModel()
        return _MODEL_SINGLETON

    if not os.path.exists(MODEL_PATH):
        _MODEL_SINGLETON = DummyModel()
        return _MODEL_SINGLETON

    _MODEL_SINGLETON = load_model(MODEL_PATH)
    return _MODEL_SINGLETON

class VideoInferenceService(object):
    """
    Keeps the last FRAMES frames from one person and predicts a word from them.
    One prediction runs at a time, on its own thread, so new frames never wait.
    """
    def __init__(self, model):
        self.model = model
        # buffer: (n, H, W, C)  -> n grows up to FRAMES
        self._buffer = np.empty((0, DIM[1], DIM[0], CHANNELS), dtype="float32")
        self._worker = threading.Thread()
        self._last_result = {"label": "none", "score": 0.0}
        
        # Frames arrive on one thread and are read on another, so both take this lock
        self._lock = threading.Lock()
        
        # Track prediction count for debugging
        self._prediction_count = 0

    def add_frame_already_normalized(self, frame_norm: np.ndarray) -> None:
        """
        Add one frame of shape (H, W, C), already scaled to 0..1, and drop the oldest.
        """
        with self._lock:
            frame_resh = np.reshape(frame_norm, (1, frame_norm.shape[0], frame_norm.shape[1], frame_norm.shape[2]))
            self._buffer = np.append(self._buffer, frame_resh, axis=0)

            if self._buffer.shape[0] > FRAMES:
                self._buffer = self._buffer[-FRAMES:]

    def ready(self) -> bool:
        with self._lock:
            return self._buffer.shape[0] == FRAMES

    def _predict_sync(self):
        """
        Predict a word from a copy of the frames, and keep the answer.
        """
        try:
            # Copy the frames while holding the lock
            with self._lock:
                if self._buffer.shape[0] < FRAMES:
                    return self._last_result  # Not ready, return cached result
                
                # Create a copy to avoid buffer modification during prediction
                buffer_snapshot = np.copy(self._buffer)
            
            # The model expects a batch, so this is a batch of one
            inp = buffer_snapshot.reshape(1, *buffer_snapshot.shape)  # (1, T, H, W, C)
            
            preds = self.model.predict(inp, verbose=0)[0]  # (num_classes,)
            
            best_idx = int(np.argmax(preds))
            best_prob = float(preds[best_idx])

            if best_prob > THRESHOLD:
                label = LABELS.get(best_idx, str(best_idx))
            else:
                label = "none"

            # Update result safely
            with self._lock:
                self._last_result = {"label": label, "score": best_prob}
                self._prediction_count += 1
            
            return self._last_result
            
        except Exception as e:
            # A failed prediction is logged, and the server keeps running
            import logging
            logging.error(f"[PREDICTION ERROR] {e}", exc_info=True)
            return self._last_result  # Return last known good result

    def maybe_launch_prediction(self) -> bool:
        """
        Start a prediction unless one is already running.
        Returns True if a new prediction was started, False otherwise.
        """
        if not self.ready():
            return False
        if not self._worker.is_alive():
            self._worker = threading.Thread(target=self._predict_sync, daemon=True)
            self._worker.start()
            return True
        return False

    def current_result(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._last_result)
    
    def cleanup(self):
        """
        Drop this person's frames, and wait briefly for a running prediction.
        """
        with self._lock:
            # Clear buffer to free memory
            self._buffer = np.empty((0, DIM[1], DIM[0], CHANNELS), dtype="float32")
            
        # Wait for any running prediction thread to finish (with timeout)
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)  # Wait max 2 seconds
