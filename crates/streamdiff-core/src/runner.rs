use crate::config::RunnerConfig;
use crate::schema::{Detection, VlmEvent};
use crate::stdio::StdioRunner;
use crate::tracker::TrackerConfig;
use crate::video::Frame;
use crate::vlm::{OpenaiVlmOptions, OpenaiVlmRunner};
use crate::yolo::{OnnxYoloOptions, OnnxYoloRunner};
use anyhow::Result;
use std::thread;
use std::time::Duration;

#[derive(Debug, Default)]
pub struct RunnerOutput {
    /// True when the runner deliberately did no inference on this frame (e.g. frame sampling).
    pub skipped: bool,
    pub detections: Vec<Detection>,
    pub vlm_events: Vec<VlmEvent>,
    /// Set when this frame failed in a way that shouldn't end the run, e.g. a VLM timeout.
    pub error: Option<String>,
}

pub trait Runner {
    fn runtime_name(&self) -> &'static str;
    fn run_frame(&mut self, run_id: &str, frame: &Frame) -> Result<RunnerOutput>;
}

pub fn build_runner(cfg: &RunnerConfig) -> Result<Box<dyn Runner>> {
    match cfg {
        RunnerConfig::Stub {
            simulated_latency_ms,
            detections_per_frame,
        } => Ok(Box::new(StubRunner {
            simulated_latency_ms: *simulated_latency_ms,
            detections_per_frame: *detections_per_frame,
        })),
        RunnerConfig::OnnxYolo {
            model_path,
            input_size,
            conf_threshold,
            iou_threshold,
            labels_path,
            enable_tracking,
            track_high_thresh,
            track_low_thresh,
            track_match_iou,
            track_max_lost_frames,
        } => Ok(Box::new(OnnxYoloRunner::new(OnnxYoloOptions {
            model_path: model_path.clone(),
            input_size: *input_size,
            conf_threshold: *conf_threshold,
            iou_threshold: *iou_threshold,
            labels_path: labels_path.clone(),
            enable_tracking: *enable_tracking,
            tracker: TrackerConfig {
                high_thresh: *track_high_thresh,
                low_thresh: *track_low_thresh,
                match_iou_thresh: *track_match_iou,
                max_lost_frames: *track_max_lost_frames,
                velocity_alpha: 0.5,
            },
        })?)),
        RunnerConfig::OpenaiVlm {
            endpoint,
            model,
            prompt,
            api_key_env,
            sample_every_n_frames,
            stream,
            max_tokens,
            temperature,
            jpeg_quality,
            timeout_secs,
            event_type,
            json_mode,
            report_usage,
            avoid_prompt_cache,
        } => Ok(Box::new(OpenaiVlmRunner::new(OpenaiVlmOptions {
            endpoint: endpoint.clone(),
            model: model.clone(),
            prompt: prompt.clone(),
            api_key_env: api_key_env.clone(),
            sample_every_n_frames: *sample_every_n_frames,
            stream: *stream,
            max_tokens: *max_tokens,
            temperature: *temperature,
            jpeg_quality: *jpeg_quality,
            timeout_secs: *timeout_secs,
            event_type: event_type.clone(),
            json_mode: *json_mode,
            report_usage: *report_usage,
            avoid_prompt_cache: *avoid_prompt_cache,
        })?)),
        RunnerConfig::StdioJsonl {
            command,
            timeout_secs,
        } => Ok(Box::new(StdioRunner::new(
            command,
            Duration::from_secs((*timeout_secs).max(1)),
        )?)),
    }
}

pub struct StubRunner {
    simulated_latency_ms: f64,
    detections_per_frame: usize,
}

impl Runner for StubRunner {
    fn runtime_name(&self) -> &'static str {
        "stub"
    }

    fn run_frame(&mut self, run_id: &str, frame: &Frame) -> Result<RunnerOutput> {
        if self.simulated_latency_ms > 0.0 {
            thread::sleep(Duration::from_secs_f64(self.simulated_latency_ms / 1000.0));
        }

        let w = frame.width as f32;
        let h = frame.height as f32;
        let mut detections = Vec::with_capacity(self.detections_per_frame);
        for i in 0..self.detections_per_frame {
            let offset = (i as f32) * 12.0;
            detections.push(Detection {
                run_id: run_id.to_string(),
                frame_idx: frame.index,
                stream_ts_ms: frame.stream_ts_ms,
                track_id: Some(i as i64 + 1),
                class_id: 0,
                class_name: "object".to_string(),
                score: 0.90,
                x1: (0.1 * w + offset).min(w - 10.0),
                y1: (0.1 * h + offset).min(h - 10.0),
                x2: (0.4 * w + offset).min(w),
                y2: (0.4 * h + offset).min(h),
            });
        }

        Ok(RunnerOutput {
            skipped: false,
            detections,
            ..Default::default()
        })
    }
}
