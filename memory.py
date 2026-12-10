"""Episodic memory: gated write, on-demand read.
   Novelty detection and hazard detection are used to decide whether to store a new frame.
   The memory can be queried for nearby frames, or for frames with similar embeddings.
   The memory is implemented as a FAISS index for fast similarity search, and a deque for recent embeddings.
   The memory stores the following information for each frame:
   - Visual embedding (from a frame encoder)
   - Rover position (x, y, z)
   - Rover heading (yaw)
   - Timestamp
   - Original camera frame number"""

import numpy as np, faiss
from collections import deque

class EpisodicMemory:
    """Episodic memory: gated write, on-demand read.
    Attributes
    dim	Embedding-- dimension (e.g. 768)
    tau_nov--	Minimum novelty threshold
    tau_haz--	Minimum hazard score threshold
    min_dist--	Minimum rover movement in metres
    recent--	Number of recent embeddings to compare
    P_haz--	    Hazard prototype embeddings
    P_safe--	Safe terrain prototype embeddings """
    def __init__(self, dim, tau_nov=0.12, tau_haz=0.02, min_dist=1.0, recent=8, P_haz=None, P_safe=None):
        self.index = faiss.IndexFlatIP(dim)
        self.xyz, self.yaw, self.t, self.frame_id = [], [], [], []  #frame_id: Original camera frame number.
        self.tau_nov, self.tau_haz, self.min_dist = tau_nov, tau_haz, min_dist
        self.P_haz, self.P_safe = P_haz, P_safe
        self._recent = deque(maxlen=recent)         #automatically removes the oldest embedding when its maximum capacity is reached
        self.stats = {"seen": 0, "stored": 0}

    def __len__(self): return len(self.t)

    # ---------- WRITE: automatic, every frame, gated ----------
    def add(self, emb, xyz, yaw, t, frame_id, force=False):
        """Add a new frame to the episodic memory.
        emb: Visual embedding of the frame.
        xyz: Rover position.
        yaw: Rover heading.
        t: Timestamp.
        frame_id: Original frame number.
        force: Store regardless of the gate decision."""
        self.stats["seen"] += 1
        e = np.asarray(emb, np.float32).reshape(-1)
        if not force and not self._should_store(e, xyz):
            return False
        self.index.add(e.reshape(1, -1)); self._recent.append(e)
        self.xyz.append(np.asarray(xyz, np.float32)); self.yaw.append(float(yaw))   #Stores its metadata.
        self.t.append(float(t)); self.frame_id.append(int(frame_id))
        self.stats["stored"] += 1
        return True

    def _should_store(self, e, xyz):
        """There are two main conditions:
        1. Novelty detection.
        2. Hazard detection.""" 
        if not self._recent: return True
        novelty = 1.0 - float(np.max(np.stack(self._recent) @ e))
        far = np.linalg.norm(np.asarray(xyz[:2]) - self.xyz[-1][:2]) > self.min_dist
        h = 0.0
        if self.P_haz is not None:
            h = float((self.P_haz @ e).max() - (self.P_safe @ e).max())
        return (novelty > self.tau_nov and far) or h > self.tau_haz

    # ---------- READ: only when the rover calls it ----------
    def recall(self, *, xyz=None, yaw=None, lookahead=5.0, radius=4.0,
               emb=None, k=5, before_t=None):
        """One entry point. Give a pose (+lookahead) for 'what's ahead?', an embedding for
        'where have I seen something like this?', or both (embedding ranks the nearby frames)."""
        if len(self) == 0: return []
        cand = np.arange(len(self))
        if before_t is not None:
            cand = cand[np.asarray(self.t) < before_t]
        if xyz is not None:
            tgt = np.asarray(xyz[:2]) + lookahead * np.array([np.cos(yaw), np.sin(yaw)])
            d = np.linalg.norm(np.stack(self.xyz)[cand, :2] - tgt, axis=1)
            cand, dist = cand[d <= radius], d[d <= radius]
        else:
            dist = np.zeros(len(cand))
        if len(cand) == 0: return []
        if emb is not None:
            sims = np.stack([self.index.reconstruct(int(i)) for i in cand]) @ np.asarray(emb, np.float32)
            order = np.argsort(-sims)[:k]; score = sims
        else:
            order = np.argsort(dist)[:k]; score = -dist
        return [dict(frame_id=self.frame_id[int(cand[j])], xyz=self.xyz[int(cand[j])],
                     t=self.t[int(cand[j])], score=float(score[j])) for j in order]