use crate::schema::Detection;

#[derive(Debug, Clone)]
pub struct TrackerConfig {
    pub high_thresh: f32,
    pub low_thresh: f32,
    pub match_iou_thresh: f32,
    pub max_lost_frames: u64,
    pub velocity_alpha: f32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            high_thresh: 0.5,
            low_thresh: 0.1,
            match_iou_thresh: 0.25,
            max_lost_frames: 30,
            velocity_alpha: 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BoxState {
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    vx: f32,
    vy: f32,
    vw: f32,
    vh: f32,
}

impl BoxState {
    fn from_xyxy(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        let w = (x2 - x1).max(0.0);
        let h = (y2 - y1).max(0.0);
        Self {
            cx: x1 + w * 0.5,
            cy: y1 + h * 0.5,
            w,
            h,
            vx: 0.0,
            vy: 0.0,
            vw: 0.0,
            vh: 0.0,
        }
    }

    /// Box extrapolated `dt` frames past the last measurement.
    ///
    /// The state itself always holds the last measured box, so `update` derives velocity from
    /// real motion rather than from the prediction error.
    fn predict_xyxy(self, dt: f32) -> [f32; 4] {
        let cx = self.cx + self.vx * dt;
        let cy = self.cy + self.vy * dt;
        let hw = (self.w + self.vw * dt).max(1.0) * 0.5;
        let hh = (self.h + self.vh * dt).max(1.0) * 0.5;
        [cx - hw, cy - hh, cx + hw, cy + hh]
    }

    fn update(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, dt: f32, alpha: f32) {
        let nw = (x2 - x1).max(1.0);
        let nh = (y2 - y1).max(1.0);
        let ncx = x1 + nw * 0.5;
        let ncy = y1 + nh * 0.5;
        let inv_dt = 1.0 / dt.max(1.0);

        let dvx = (ncx - self.cx) * inv_dt;
        let dvy = (ncy - self.cy) * inv_dt;
        let dvw = (nw - self.w) * inv_dt;
        let dvh = (nh - self.h) * inv_dt;

        self.vx = alpha * dvx + (1.0 - alpha) * self.vx;
        self.vy = alpha * dvy + (1.0 - alpha) * self.vy;
        self.vw = alpha * dvw + (1.0 - alpha) * self.vw;
        self.vh = alpha * dvh + (1.0 - alpha) * self.vh;
        self.cx = ncx;
        self.cy = ncy;
        self.w = nw;
        self.h = nh;
    }
}

#[derive(Debug, Clone)]
struct Track {
    id: i64,
    class_id: i32,
    state: BoxState,
    last_frame: u64,
    active: bool,
}

/// Lightweight two-stage IoU multi-object tracker (high-score pass, then low-score recovery pass).
pub struct ByteTracker {
    cfg: TrackerConfig,
    next_id: i64,
    tracks: Vec<Track>,
}

impl ByteTracker {
    pub fn new(cfg: TrackerConfig) -> Self {
        Self {
            cfg,
            next_id: 1,
            tracks: Vec::new(),
        }
    }

    pub fn update(&mut self, frame_idx: u64, mut dets: Vec<Detection>) -> Vec<Detection> {
        let mut high_indices = Vec::new();
        let mut low_indices = Vec::new();
        for (i, d) in dets.iter().enumerate() {
            if d.score >= self.cfg.high_thresh {
                high_indices.push(i);
            } else if d.score >= self.cfg.low_thresh {
                low_indices.push(i);
            }
        }

        let mut track_matched = vec![false; self.tracks.len()];
        let mut det_matched = vec![false; dets.len()];

        // Stage 1: match all live/lost tracks against high-confidence detections.
        let all_track_ids: Vec<usize> = (0..self.tracks.len()).collect();
        let stage1 = greedy_iou_match(
            &self.tracks,
            &all_track_ids,
            &dets,
            &high_indices,
            frame_idx,
            self.cfg.match_iou_thresh,
        );
        for (t_idx, d_idx) in stage1 {
            apply_match(
                &mut self.tracks[t_idx],
                &mut dets[d_idx],
                frame_idx,
                self.cfg.velocity_alpha,
            );
            track_matched[t_idx] = true;
            det_matched[d_idx] = true;
        }

        // Stage 2: recover unmatched active tracks using low-confidence detections.
        let unmatched_active: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter(|(i, t)| !track_matched[*i] && t.active)
            .map(|(i, _)| i)
            .collect();
        let stage2 = greedy_iou_match(
            &self.tracks,
            &unmatched_active,
            &dets,
            &low_indices,
            frame_idx,
            self.cfg.match_iou_thresh,
        );
        for (t_idx, d_idx) in stage2 {
            apply_match(
                &mut self.tracks[t_idx],
                &mut dets[d_idx],
                frame_idx,
                self.cfg.velocity_alpha,
            );
            track_matched[t_idx] = true;
            det_matched[d_idx] = true;
        }

        for (i, track) in self.tracks.iter_mut().enumerate() {
            if !track_matched[i] {
                track.active = false;
            }
        }

        // Spawn new tracks for unmatched high-confidence detections.
        let mut out = Vec::with_capacity(dets.len());
        for (i, mut det) in dets.into_iter().enumerate() {
            if det_matched[i] {
                out.push(det);
            } else if det.score >= self.cfg.high_thresh {
                let id = self.next_id;
                self.next_id += 1;
                det.track_id = Some(id);
                self.tracks.push(Track {
                    id,
                    class_id: det.class_id,
                    state: BoxState::from_xyxy(det.x1, det.y1, det.x2, det.y2),
                    last_frame: frame_idx,
                    active: true,
                });
                out.push(det);
            }
        }

        self.tracks
            .retain(|t| frame_idx.saturating_sub(t.last_frame) <= self.cfg.max_lost_frames);
        out
    }
}

fn apply_match(track: &mut Track, det: &mut Detection, frame_idx: u64, alpha: f32) {
    let dt = frame_idx.saturating_sub(track.last_frame).max(1) as f32;
    track
        .state
        .update(det.x1, det.y1, det.x2, det.y2, dt, alpha);
    track.last_frame = frame_idx;
    track.active = true;
    det.track_id = Some(track.id);
}

fn greedy_iou_match(
    tracks: &[Track],
    track_indices: &[usize],
    dets: &[Detection],
    det_indices: &[usize],
    frame_idx: u64,
    min_iou: f32,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for &ti in track_indices {
        let dt = frame_idx.saturating_sub(tracks[ti].last_frame) as f32;
        let t_box = tracks[ti].state.predict_xyxy(dt);
        let t_cls = tracks[ti].class_id;
        for &di in det_indices {
            if dets[di].class_id != t_cls {
                continue;
            }
            let d = &dets[di];
            let iou = box_iou(t_box, [d.x1, d.y1, d.x2, d.y2]);
            if iou >= min_iou {
                pairs.push((iou, ti, di));
            }
        }
    }

    best_pairs(pairs, tracks.len(), dets.len())
        .into_iter()
        .map(|(_, ti, di)| (ti, di))
        .collect()
}

/// Greedily picks `(iou, a, b)` pairs, highest IoU first, using each `a` and `b` at most once.
pub(crate) fn best_pairs(
    mut pairs: Vec<(f32, usize, usize)>,
    a_len: usize,
    b_len: usize,
) -> Vec<(f32, usize, usize)> {
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut used_a = vec![false; a_len];
    let mut used_b = vec![false; b_len];
    pairs.retain(|&(_, a, b)| {
        let free = !used_a[a] && !used_b[b];
        if free {
            used_a[a] = true;
            used_b[b] = true;
        }
        free
    });
    pairs
}

pub fn box_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_det(
        frame_idx: u64,
        class_id: i32,
        score: f32,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
    ) -> Detection {
        Detection {
            run_id: "r".to_string(),
            frame_idx,
            stream_ts_ms: frame_idx as f64 * 33.3,
            track_id: None,
            class_id,
            class_name: format!("class_{class_id}"),
            score,
            x1,
            y1,
            x2,
            y2,
        }
    }

    #[test]
    fn maintains_id_through_low_score_and_brief_occlusion() {
        let mut tracker = ByteTracker::new(TrackerConfig {
            high_thresh: 0.5,
            low_thresh: 0.1,
            match_iou_thresh: 0.25,
            max_lost_frames: 5,
            velocity_alpha: 0.5,
        });

        let f0 = tracker.update(0, vec![mk_det(0, 0, 0.9, 10.0, 10.0, 50.0, 50.0)]);
        assert_eq!(f0[0].track_id, Some(1));

        // Low-confidence frame recovered by stage 2.
        let f1 = tracker.update(1, vec![mk_det(1, 0, 0.2, 12.0, 10.0, 52.0, 50.0)]);
        assert_eq!(f1[0].track_id, Some(1));

        // Brief occlusion (no detections).
        let f2 = tracker.update(2, vec![]);
        assert!(f2.is_empty());

        // Reappearance within max_lost_frames keeps ID 1.
        let f3 = tracker.update(3, vec![mk_det(3, 0, 0.85, 16.0, 10.0, 56.0, 50.0)]);
        assert_eq!(f3[0].track_id, Some(1));
    }

    #[test]
    fn separates_classes_even_with_identical_boxes() {
        let mut tracker = ByteTracker::new(TrackerConfig::default());
        let f0 = tracker.update(
            0,
            vec![
                mk_det(0, 0, 0.9, 10.0, 10.0, 60.0, 60.0),
                mk_det(0, 2, 0.9, 10.0, 10.0, 60.0, 60.0),
            ],
        );
        assert_eq!(f0.len(), 2);
        assert_ne!(f0[0].track_id, f0[1].track_id);
    }

    /// Feeds ten frames of a 40px box moving 20px per frame.
    fn track_moving_box() -> ByteTracker {
        let mut tracker = ByteTracker::new(TrackerConfig::default());
        for i in 0..10u64 {
            let x = i as f32 * 20.0;
            let out = tracker.update(i, vec![mk_det(i, 0, 0.9, x, 10.0, x + 40.0, 50.0)]);
            assert_eq!(out[0].track_id, Some(1));
        }
        tracker
    }

    #[test]
    fn keeps_id_of_a_moving_object_through_occlusion() {
        let mut tracker = track_moving_box();
        for i in 10..13 {
            tracker.update(i, vec![]);
        }
        let out = tracker.update(13, vec![mk_det(13, 0, 0.9, 260.0, 10.0, 300.0, 50.0)]);
        assert_eq!(out[0].track_id, Some(1));
    }

    #[test]
    fn keeps_id_of_a_moving_object_across_dropped_frames() {
        let mut tracker = track_moving_box();
        let out = tracker.update(13, vec![mk_det(13, 0, 0.9, 260.0, 10.0, 300.0, 50.0)]);
        assert_eq!(out[0].track_id, Some(1));
    }
}
