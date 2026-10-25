"""
[NHIỆM VỤ 3] Mô-đun Truy vết đa đối tượng DeepSORT & Ổn định danh tính (src/tracker.py).
- Cài đặt đầy đủ Bộ lọc Kalman 8 chiều trạng thái (cx, cy, a, h, vx, vy, va, vh).
- Thuật toán Matching Cascade & Hungarian (scipy.optimize.linear_sum_assignment) kết hợp:
  + Khoảng cách động học Mahalanobis d^(1)(i, j) (có cổng kiểm định Chi-bình phương 95%)
  + Khoảng cách ngoại hình Cosine nhỏ nhất d^(2)(i, j) trên ngân hàng đặc trưng của Track:
    c_{i,j} = lambda * d^(1)(i, j) + (1 - lambda) * d^(2)(i, j)
- Hỗ trợ chuyển đổi chế độ 'deepsort' và 'sort' (thuần hình học IoU) phục vụ thực nghiệm đối chứng (Ablation Study).
- Tích hợp Bỏ phiếu đa số trên cửa sổ trượt thời gian (Temporal Majority Voting) chống nhấp nháy tên.
"""

from __future__ import annotations

from collections import Counter, deque
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linear_sum_assignment

from src.config import (
    DEFAULT_LAMBDA_WEIGHT,
    DEFAULT_MAX_AGE,
    DEFAULT_MAX_COSINE_DIST,
    DEFAULT_N_INIT,
    DEFAULT_REID_THETA,
    DEFAULT_VOTING_WINDOW,
    MAX_TRAJECTORY_LEN,
    UNKNOWN_ID,
)

# Ngưỡng phân vị 0.95 của phân phối Chi-bình phương với 4 bậc tự do (cx, cy, a, h)
CHI2_INV_95_4DOF = 9.4877
INFTY_COST = 1e5


def xyxy_to_cxcyah(bbox_xyxy: tuple[int, int, int, int]) -> np.ndarray:
    """Chuyển đổi (x1, y1, x2, y2) -> (center_x, center_y, aspect_ratio=w/h, height)."""
    x1, y1, x2, y2 = bbox_xyxy
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w / h, h], dtype=np.float64)


def cxcyah_to_xyxy(mean_4d: np.ndarray) -> tuple[int, int, int, int]:
    """Chuyển đổi trạng thái (cx, cy, a, h) -> (x1, y1, x2, y2)."""
    cx, cy, a, h = mean_4d[:4]
    h = max(10.0, float(h))
    w = max(8.0, float(a * h))
    x1 = int(round(cx - 0.5 * w))
    y1 = int(round(cy - 0.5 * h))
    x2 = int(round(cx + 0.5 * w))
    y2 = int(round(cy + 0.5 * h))
    return (x1, y1, x2, y2)


def iou_batch(bboxes_a: np.ndarray, bboxes_b: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU giữa (M, 4) và (N, 4) theo định dạng (x1, y1, x2, y2)."""
    if len(bboxes_a) == 0 or len(bboxes_b) == 0:
        return np.zeros((len(bboxes_a), len(bboxes_b)), dtype=np.float64)

    xx1 = np.maximum(bboxes_a[:, None, 0], bboxes_b[None, :, 0])
    yy1 = np.maximum(bboxes_a[:, None, 1], bboxes_b[None, :, 1])
    xx2 = np.minimum(bboxes_a[:, None, 2], bboxes_b[None, :, 2])
    yy2 = np.minimum(bboxes_a[:, None, 3], bboxes_b[None, :, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(1.0, (bboxes_a[:, 2] - bboxes_a[:, 0]) * (bboxes_a[:, 3] - bboxes_a[:, 1]))
    area_b = np.maximum(1.0, (bboxes_b[:, 2] - bboxes_b[:, 0]) * (bboxes_b[:, 3] - bboxes_b[:, 1]))

    union = area_a[:, None] + area_b[None, :] - inter_area
    return inter_area / np.maximum(1e-6, union)


class KalmanFilter8D:
    """Bộ lọc Kalman chuyển động vận tốc không đổi 8 chiều chuẩn của DeepSORT."""

    def __init__(self) -> None:
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, dtype=np.float64)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float64)

        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        h = measurement[3]
        std = [
            2 * self._std_weight_position * h,
            2 * self._std_weight_position * h,
            1e-2,
            2 * self._std_weight_position * h,
            10 * self._std_weight_velocity * h,
            10 * self._std_weight_velocity * h,
            1e-5,
            10 * self._std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        innovation_cov = np.diag(np.square(std))
        proj_mean = self._update_mat @ mean
        proj_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov
        return proj_mean, proj_cov

    def update(
        self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        proj_mean, proj_cov = self.project(mean, covariance)
        chol_factor, lower = cho_factor(proj_cov, lower=True, check_finite=False)
        kalman_gain = cho_solve((chol_factor, lower), (covariance @ self._update_mat.T).T, check_finite=False).T
        innovation = measurement - proj_mean

        new_mean = mean + innovation @ kalman_gain.T
        new_covariance = covariance - kalman_gain @ proj_cov @ kalman_gain.T
        return new_mean, new_covariance

    def gating_distance(
        self, mean: np.ndarray, covariance: np.ndarray, measurements: np.ndarray
    ) -> np.ndarray:
        """Tính bình phương khoảng cách Mahalanobis d^(1)(i, j) tới các phép đo."""
        proj_mean, proj_cov = self.project(mean, covariance)
        d = measurements - proj_mean
        cholesky_factor = np.linalg.cholesky(proj_cov)
        z = np.linalg.solve(cholesky_factor, d.T)
        return np.sum(z * z, axis=0)


class TrackState:
    TENTATIVE = 1
    CONFIRMED = 2
    DELETED = 3


class Track:
    """Đối tượng quỹ đạo đơn lẻ lưu trạng thái Kalman, ngân hàng ngoại hình và lịch sử bỏ phiếu tên."""

    def __init__(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        track_id: int,
        n_init: int,
        max_age: int,
        voting_window: int,
        embedding: np.ndarray | None = None,
        raw_name: str = UNKNOWN_ID,
        similarity: float = 0.0,
    ) -> None:
        self.mean = mean
        self.covariance = covariance
        self.track_id = track_id
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.state = TrackState.CONFIRMED if n_init <= 1 else TrackState.TENTATIVE
        self._n_init = n_init
        self._max_age = max_age

        self.features: deque[np.ndarray] = deque(maxlen=30)
        self.last_embedding: np.ndarray | None = None
        if embedding is not None:
            self.features.append(embedding)
            self.last_embedding = embedding

        self.vote_history: deque[tuple[str, float]] = deque(maxlen=voting_window)
        self.vote_history.append((raw_name, similarity))
        self.locked_member: str | None = None

        self.trajectory: deque[tuple[int, int]] = deque(maxlen=MAX_TRAJECTORY_LEN)
        self._append_foot_point()

    def _append_foot_point(self) -> None:
        x1, y1, x2, y2 = self.to_xyxy()
        foot = (int((x1 + x2) // 2), int(y2))
        self.trajectory.append(foot)

    def to_xyxy(self) -> tuple[int, int, int, int]:
        return cxcyah_to_xyxy(self.mean)

    def predict(self, kf: KalmanFilter8D) -> None:
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    def update(
        self,
        kf: KalmanFilter8D,
        bbox_xyxy: tuple[int, int, int, int],
        embedding: np.ndarray | None,
        raw_name: str,
        similarity: float,
    ) -> None:
        measurement = xyxy_to_cxcyah(bbox_xyxy)
        self.mean, self.covariance = kf.update(self.mean, self.covariance, measurement)

        if embedding is not None:
            self.features.append(embedding)
            if self.last_embedding is None:
                self.last_embedding = embedding
            else:
                ema = 0.80 * self.last_embedding + 0.20 * embedding
                self.last_embedding = ema / (np.linalg.norm(ema) + 1e-8)

        self.vote_history.append((raw_name, similarity))
        self._append_foot_point()

        self.hits += 1
        self.time_since_update = 0
        if self.state == TrackState.TENTATIVE and self.hits >= self._n_init:
            self.state = TrackState.CONFIRMED

    def mark_missed(self) -> None:
        if self.state == TrackState.TENTATIVE or self.time_since_update > self._max_age:
            self.state = TrackState.DELETED

    def is_confirmed(self) -> bool:
        return self.state == TrackState.CONFIRMED

    def is_deleted(self) -> bool:
        return self.state == TrackState.DELETED

    def get_stable_identity(self, theta: float = DEFAULT_REID_THETA) -> tuple[str, float]:
        """
        Làm mượt danh tính theo cửa sổ thời gian (Temporal Majority Voting):
        - Chống nhấp nháy nhãn tên khi đối tượng bị mờ chuyển động hoặc xoay góc khuất.
        """
        if not self.vote_history:
            return UNKNOWN_ID, 0.0

        member_votes: Counter[str] = Counter()
        member_sims: dict[str, list[float]] = {}
        all_sims = [s for _, s in self.vote_history]

        for name, sim in self.vote_history:
            if name != UNKNOWN_ID:
                member_votes[name] += 1
                member_sims.setdefault(name, []).append(sim)

        if not member_votes:
            return UNKNOWN_ID, float(np.mean(all_sims[-5:]))

        best_member, count = member_votes.most_common(1)[0]
        avg_member_sim = float(np.mean(member_sims[best_member]))
        total_votes = len(self.vote_history)

        # Chiếm ít nhất 35% số phiếu trong cửa sổ gần nhất (hoặc >= 2 phiếu lúc mới khởi tạo)
        min_required = max(1, int(np.ceil(0.35 * total_votes))) if total_votes >= 4 else 1
        if count >= min_required and avg_member_sim >= (theta - 0.03):
            self.locked_member = best_member
            return best_member, avg_member_sim

        # Giữ trễ nhẹ (hysteresis) nếu trước đó đã khóa tên thành viên rất chắc chắn
        if self.locked_member == best_member and count >= 2 and avg_member_sim >= (theta - 0.06):
            return best_member, avg_member_sim

        return UNKNOWN_ID, float(all_sims[-1])


class DeepSORTTracker:
    """
    Bộ quản lý truy vết đa đối tượng DeepSORT (hỗ trợ cả chế độ SORT thuần túy để đối chứng).
    """

    def __init__(
        self,
        max_age: int = DEFAULT_MAX_AGE,
        n_init: int = DEFAULT_N_INIT,
        max_cosine_dist: float = DEFAULT_MAX_COSINE_DIST,
        max_iou_dist: float = 0.70,
        lambda_weight: float = DEFAULT_LAMBDA_WEIGHT,
        voting_window: int = DEFAULT_VOTING_WINDOW,
        mode: str = "deepsort",
    ) -> None:
        self.max_age = max_age
        self.n_init = n_init
        self.max_cosine_dist = max_cosine_dist
        self.max_iou_dist = max_iou_dist
        self.lambda_weight = lambda_weight
        self.voting_window = voting_window
        self.mode = mode.lower()  # "deepsort" hoặc "sort"

        self.kf = KalmanFilter8D()
        self.tracks: list[Track] = []
        self._next_id = 1
        self.total_id_switches = 0

    def reset(self) -> None:
        """Đặt lại toàn bộ trạng thái truy vết khi chuyển đổi nguồn video mới."""
        self.tracks = []
        self._next_id = 1
        self.total_id_switches = 0

    def _appearance_distance_matrix(
        self, track_indices: list[int], det_indices: list[int], detections: list[dict]
    ) -> np.ndarray:
        """Tính khoảng cách ngoại hình Cosine nhỏ nhất d^(2)(i, j) giữa ngân hàng Track và Detection."""
        cost_mat = np.zeros((len(track_indices), len(det_indices)), dtype=np.float64)
        det_embs = np.stack([detections[j]["embedding"] for j in det_indices], axis=0)  # (D, 512)

        for row_idx, trk_idx in enumerate(track_indices):
            trk = self.tracks[trk_idx]
            if not trk.features:
                cost_mat[row_idx, :] = self.max_cosine_dist
                continue
            bank = np.stack(list(trk.features), axis=0)  # (B, 512)
            # Khoảng cách Cosine = 1 - Cosine Similarity
            dists = 1.0 - (bank @ det_embs.T)            # (B, D)
            cost_mat[row_idx, :] = np.maximum(0.0, np.min(dists, axis=0))
        return cost_mat

    def _combined_cost_matrix(
        self, track_indices: list[int], det_indices: list[int], detections: list[dict]
    ) -> np.ndarray:
        """
        Công thức (2) trong đề cương:
            c_{i,j} = lambda * d^(1)(i, j) + (1 - lambda) * d^(2)(i, j)
        kèm cổng loại trừ (gating) cho cả động học Mahalanobis và ngoại hình Cosine.
        """
        measurements = np.stack([xyxy_to_cxcyah(detections[j]["bbox"]) for j in det_indices], axis=0)
        d_app = self._appearance_distance_matrix(track_indices, det_indices, detections)
        cost = np.zeros_like(d_app)

        for row_idx, trk_idx in enumerate(track_indices):
            trk = self.tracks[trk_idx]
            d_maha = self.kf.gating_distance(trk.mean, trk.covariance, measurements)
            norm_maha = d_maha / CHI2_INV_95_4DOF  # Chuẩn hóa về thang [0, 1] trong vùng cổng hợp lệ

            combined = self.lambda_weight * norm_maha + (1.0 - self.lambda_weight) * d_app[row_idx]
            # Áp dụng cổng kiểm định kép: vượt ngưỡng động học HOẶC vượt ngưỡng ngoại hình -> vô cực
            invalid_mask = (d_maha > CHI2_INV_95_4DOF * 2.2) | (d_app[row_idx] > self.max_cosine_dist)
            combined[invalid_mask] = INFTY_COST
            cost[row_idx] = combined

        return cost

    def _iou_cost_matrix(
        self, track_indices: list[int], det_indices: list[int], detections: list[dict]
    ) -> np.ndarray:
        if not track_indices or not det_indices:
            return np.zeros((len(track_indices), len(det_indices)), dtype=np.float64)
        trk_boxes = np.array([self.tracks[i].to_xyxy() for i in track_indices], dtype=np.float64)
        det_boxes = np.array([detections[j]["bbox"] for j in det_indices], dtype=np.float64)
        ious = iou_batch(trk_boxes, det_boxes)
        cost = 1.0 - ious
        cost[cost > self.max_iou_dist] = INFTY_COST
        return cost

    @staticmethod
    def _solve_hungarian(
        cost_matrix: np.ndarray,
        track_indices: list[int],
        det_indices: list[int],
        max_cost: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if cost_matrix.size == 0:
            return [], list(track_indices), list(det_indices)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches: list[tuple[int, int]] = []
        unmatched_tracks = list(track_indices)
        unmatched_dets = list(det_indices)

        for r, c in zip(row_ind, col_ind):
            t_idx = track_indices[r]
            d_idx = det_indices[c]
            if cost_matrix[r, c] > max_cost:
                continue
            matches.append((t_idx, d_idx))
            unmatched_tracks.remove(t_idx)
            unmatched_dets.remove(d_idx)

        return matches, unmatched_tracks, unmatched_dets

    def _match_deepsort(
        self, detections: list[dict]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        confirmed_tracks = [i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconfirmed_tracks = [i for i, t in enumerate(self.tracks) if not t.is_confirmed()]

        det_indices = list(range(len(detections)))
        matches_a: list[tuple[int, int]] = []
        unmatched_dets = list(det_indices)

        # Bước 1: Matching Cascade ưu tiên các Track vừa mới cập nhật gần đây nhất
        has_embeddings = len(detections) > 0 and detections[0].get("embedding") is not None
        if self.mode == "deepsort" and has_embeddings and confirmed_tracks:
            for level in range(1, self.max_age + 1):
                if not unmatched_dets:
                    break
                tracks_at_level = [
                    k for k in confirmed_tracks if self.tracks[k].time_since_update == level
                ]
                if not tracks_at_level:
                    continue
                cost_mat = self._combined_cost_matrix(tracks_at_level, unmatched_dets, detections)
                lvl_matches, _, unmatched_dets = self._solve_hungarian(
                    cost_mat, tracks_at_level, unmatched_dets, max_cost=INFTY_COST - 1.0
                )
                matches_a.extend(lvl_matches)

            matched_trk_set = {t_idx for t_idx, _ in matches_a}
            rem_confirmed = [
                k for k in confirmed_tracks
                if k not in matched_trk_set and self.tracks[k].time_since_update == 1
            ]
            unmatched_older = [
                k for k in confirmed_tracks
                if k not in matched_trk_set and self.tracks[k].time_since_update > 1
            ]
            iou_candidates = unconfirmed_tracks + rem_confirmed
        else:
            # Chế độ SORT thuần túy: chỉ dùng IoU + Kalman, không dùng vector ngoại hình
            iou_candidates = confirmed_tracks + unconfirmed_tracks
            unmatched_older = []

        # Bước 2: Ghép cặp bằng khoảng cách hình học IoU cho các Track mới / chưa khớp ở frame liền kề
        iou_cost = self._iou_cost_matrix(iou_candidates, unmatched_dets, detections)
        matches_b, unmatched_iou_tracks, unmatched_dets = self._solve_hungarian(
            iou_cost, iou_candidates, unmatched_dets, max_cost=self.max_iou_dist
        )

        matches = matches_a + matches_b
        unmatched_tracks = list(set(unmatched_iou_tracks + unmatched_older))
        return matches, unmatched_tracks, unmatched_dets

    def update(
        self,
        detections_with_reid: list[dict],
        theta: float = DEFAULT_REID_THETA,
    ) -> list[dict]:
        """
        Cập nhật trạng thái truy vết ở khung hình hiện tại.

        Args:
            detections_with_reid: Danh sách dict chứa:
                {
                    "bbox": (x1, y1, x2, y2),
                    "conf": float,
                    "embedding": np.ndarray (512,) | None,
                    "raw_name": str,
                    "similarity": float
                }
            theta: Ngưỡng tin cậy Cosine định danh 5 thành viên.

        Returns:
            Danh sách các đối tượng đang hoạt động (active_tracks):
                [
                    {
                        "track_id": int,
                        "member_id": str,       # "Khanh".."Nghi" hoặc "Unknown"
                        "stable_name": str,     # Tên tiếng Việt hoặc Unknown
                        "similarity": float,
                        "bbox": (x1, y1, x2, y2),
                        "trajectory": list[(x, y)]
                    },
                    ...
                ]
        """
        # 1. Dự đoán vị trí mới của toàn bộ Track qua Kalman Filter
        for trk in self.tracks:
            trk.predict(self.kf)

        # 2. Liên kết dữ liệu (Data Association)
        matches, unmatched_tracks, unmatched_dets = self._match_deepsort(detections_with_reid)

        # 3. Cập nhật các Track ghép cặp thành công
        for t_idx, d_idx in matches:
            det = detections_with_reid[d_idx]
            prev_id_name, _ = self.tracks[t_idx].get_stable_identity(theta=theta)
            self.tracks[t_idx].update(
                self.kf,
                bbox_xyxy=det["bbox"],
                embedding=det.get("embedding"),
                raw_name=det.get("raw_name", UNKNOWN_ID),
                similarity=float(det.get("similarity", 0.0)),
            )
            new_id_name, _ = self.tracks[t_idx].get_stable_identity(theta=theta)
            if (
                prev_id_name != UNKNOWN_ID
                and new_id_name != UNKNOWN_ID
                and prev_id_name != new_id_name
            ):
                self.total_id_switches += 1

        # 4. Đánh dấu các Track bị khuất / mất dấu tạm thời
        for t_idx in unmatched_tracks:
            self.tracks[t_idx].mark_missed()

        # 5. Khởi tạo Track mới cho đối tượng vừa bước vào khung hình
        for d_idx in unmatched_dets:
            det = detections_with_reid[d_idx]
            mean, cov = self.kf.initiate(xyxy_to_cxcyah(det["bbox"]))
            new_track = Track(
                mean=mean,
                covariance=cov,
                track_id=self._next_id,
                n_init=self.n_init,
                max_age=self.max_age,
                voting_window=self.voting_window,
                embedding=det.get("embedding"),
                raw_name=det.get("raw_name", UNKNOWN_ID),
                similarity=float(det.get("similarity", 0.0)),
            )
            self.tracks.append(new_track)
            self._next_id += 1

        # 6. Loại bỏ các Track đã quá hạn max_age
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        # 7. Xuất danh sách các Track đang hiển thị ổn định trên khung hình
        from src.config import get_member_display_name

        active_outputs: list[dict] = []
        for trk in self.tracks:
            if not trk.is_confirmed() or trk.time_since_update > 1:
                continue
            member_id, stable_sim = trk.get_stable_identity(theta=theta)
            active_outputs.append(
                {
                    "track_id": trk.track_id,
                    "member_id": member_id,
                    "stable_name": get_member_display_name(member_id, use_vietnamese=True),
                    "similarity": stable_sim,
                    "bbox": trk.to_xyxy(),
                    "trajectory": list(trk.trajectory),
                }
            )

        active_outputs.sort(key=lambda item: item["track_id"])
        return active_outputs
