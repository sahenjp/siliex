//! Opt-in, thread-local wall-clock breakdown for the CPU benchmark.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

thread_local! {
    static STAGES: RefCell<Option<BTreeMap<&'static str, Duration>>> = const { RefCell::new(None) };
}

pub fn begin() {
    STAGES.with(|stages| *stages.borrow_mut() = Some(BTreeMap::new()));
}

pub fn report(phase: &str) {
    if let Some(mut stages) = STAGES.with(|stages| stages.borrow_mut().take()) {
        let activation = stages.get("Activation").copied().unwrap_or_default();
        if let Some(gate_up) = stages.remove("Gate+Up+activation") {
            stages.insert("Gate+Up", gate_up.saturating_sub(activation));
        }
        eprintln!("[CPU profile] {phase} (input preparation and pool overhead are included in stage totals)");
        for (stage, time) in stages {
            eprintln!("  {stage:22} {:9.3} ms", time.as_secs_f64() * 1000.0);
        }
    }
}

pub(crate) fn active() -> bool {
    STAGES.with(|stages| stages.borrow().is_some())
}

pub(crate) fn add(stage: &'static str, time: Duration) {
    STAGES.with(|stages| {
        if let Some(stages) = &mut *stages.borrow_mut() {
            *stages.entry(stage).or_default() += time;
        }
    });
}

pub(crate) struct Stamp(Option<Instant>);

impl Stamp {
    pub(crate) fn new() -> Self {
        Self(active().then(Instant::now))
    }

    pub(crate) fn mark(&mut self, stage: &'static str) {
        if let Some(prev) = &mut self.0 {
            let now = Instant::now();
            add(stage, now.duration_since(*prev));
            *prev = now;
        }
    }
}

pub(crate) struct Timer(&'static str, Option<Instant>);

impl Timer {
    pub(crate) fn new(stage: &'static str) -> Self {
        Self(stage, active().then(Instant::now))
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some(start) = self.1 {
            add(self.0, start.elapsed());
        }
    }
}
