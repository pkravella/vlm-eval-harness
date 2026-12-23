use crate::config::ClockMode;
use std::thread;
use std::time::{Duration, Instant};

/// Pacing decision for an incoming video frame.
#[derive(Debug, Clone, Copy)]
pub enum FrameAction {
    /// Proceed with inference now; `start_ts_ms` is monotonic elapsed ms since run start.
    Process { start_ts_ms: f64 },
    /// Skip inference because the real-time clock is already past the frame's deadline.
    Drop { observed_ts_ms: f64 },
}

pub struct ClockController {
    mode: ClockMode,
    deadline_ms: f64,
    origin: Option<Instant>,
}

impl ClockController {
    pub fn new(mode: ClockMode, deadline_ms: f64) -> Self {
        Self {
            mode,
            deadline_ms,
            origin: None,
        }
    }

    pub fn elapsed_ms(&self) -> f64 {
        self.origin
            .map(|o| o.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0)
    }

    pub fn begin_frame(&mut self, stream_ts_ms: f64) -> FrameAction {
        let origin = *self.origin.get_or_insert_with(Instant::now);

        match self.mode {
            ClockMode::Deterministic => FrameAction::Process {
                start_ts_ms: origin.elapsed().as_secs_f64() * 1000.0,
            },
            ClockMode::Realtime => {
                let due = Duration::from_secs_f64((stream_ts_ms / 1000.0).max(0.0));
                let elapsed = origin.elapsed();
                if elapsed < due {
                    thread::sleep(due - elapsed);
                    FrameAction::Process {
                        start_ts_ms: origin.elapsed().as_secs_f64() * 1000.0,
                    }
                } else {
                    let lateness_ms = (elapsed - due).as_secs_f64() * 1000.0;
                    if lateness_ms > self.deadline_ms {
                        FrameAction::Drop {
                            observed_ts_ms: elapsed.as_secs_f64() * 1000.0,
                        }
                    } else {
                        FrameAction::Process {
                            start_ts_ms: elapsed.as_secs_f64() * 1000.0,
                        }
                    }
                }
            }
        }
    }

    pub fn finish_frame(&self, stream_ts_ms: f64, start_ts_ms: f64) -> (f64, f64, bool) {
        let end_ts_ms = self.elapsed_ms();
        let latency_ms = match self.mode {
            ClockMode::Deterministic => (end_ts_ms - start_ts_ms).max(0.0),
            ClockMode::Realtime => (end_ts_ms - stream_ts_ms).max(0.0),
        };
        let deadline_missed = latency_ms > self.deadline_ms;
        (end_ts_ms, latency_ms, deadline_missed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_never_drops() {
        let mut clock = ClockController::new(ClockMode::Deterministic, 33.3);
        let action = clock.begin_frame(1000.0);
        assert!(matches!(action, FrameAction::Process { .. }));
    }

    #[test]
    fn realtime_drops_late_frame() {
        let mut clock = ClockController::new(ClockMode::Realtime, 10.0);
        let _ = clock.begin_frame(0.0);
        thread::sleep(Duration::from_millis(40));
        let action = clock.begin_frame(0.0);
        assert!(matches!(action, FrameAction::Drop { .. }));
    }
}
