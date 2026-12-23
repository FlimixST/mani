use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use super::image::{self, DecodedImage};

pub const WORKERS_MAX: usize = 4;
pub const QUEUE_MAX: usize = 256;
pub const COMPLETED_MAX: usize = 256;

pub struct LoaderOptions {
    pub worker_count: u8,
    pub on_ready: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl Default for LoaderOptions {
    fn default() -> Self {
        Self {
            worker_count: 2,
            on_ready: None,
        }
    }
}

#[derive(Debug)]
pub struct CompletedImage {
    pub key_hash: u64,
    pub image: Option<DecodedImage>,
}

struct DecodeJob {
    key_hash: u64,
    path: PathBuf,
    max_dim_px: u32,
}

struct SharedState {
    stopping: bool,
    pending: VecDeque<DecodeJob>,
    completed: VecDeque<CompletedImage>,
    in_flight: HashSet<u64>,
    on_ready: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// Background worker pool that decodes and downscales images off the main thread.
pub struct AsyncImageLoader {
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl AsyncImageLoader {
    pub fn new(options: LoaderOptions) -> Self {
        let count = (options.worker_count as usize).clamp(1, WORKERS_MAX);
        let shared = Arc::new((
            Mutex::new(SharedState {
                stopping: false,
                pending: VecDeque::new(),
                completed: VecDeque::new(),
                in_flight: HashSet::new(),
                on_ready: options.on_ready,
            }),
            Condvar::new(),
        ));

        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            let shared_clone = Arc::clone(&shared);
            workers.push(thread::spawn(move || worker_main(shared_clone)));
        }

        Self { shared, workers }
    }

    /// Queues a file decode job if not already in flight. Returns true when enqueued.
    pub fn request(&self, key_hash: u64, path: impl Into<PathBuf>, max_dim_px: u32) -> bool {
        let path = path.into();
        if path.as_os_str().is_empty() {
            return false;
        }
        let (lock, cvar) = &*self.shared;
        let mut state = lock.lock().unwrap();
        if state.stopping || state.in_flight.contains(&key_hash) || state.pending.len() >= QUEUE_MAX
        {
            return false;
        }
        state.in_flight.insert(key_hash);
        state.pending.push_back(DecodeJob {
            key_hash,
            path,
            max_dim_px,
        });
        cvar.notify_one();
        true
    }

    /// Drains finished decode results without blocking.
    pub fn poll_completed(&self, max_count: usize) -> Vec<CompletedImage> {
        if max_count == 0 {
            return Vec::new();
        }
        let (lock, _) = &*self.shared;
        let mut state = lock.lock().unwrap();
        let count = max_count.min(state.completed.len());
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(item) = state.completed.pop_front() {
                state.in_flight.remove(&item.key_hash);
                out.push(item);
            }
        }
        out
    }

    pub fn pending_count(&self) -> usize {
        let (lock, _) = &*self.shared;
        lock.lock().unwrap().in_flight.len()
    }
}

impl Drop for AsyncImageLoader {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        {
            let mut state = lock.lock().unwrap();
            state.stopping = true;
            cvar.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_main(shared: Arc<(Mutex<SharedState>, Condvar)>) {
    let (lock, cvar) = &*shared;
    loop {
        let job = {
            let mut state = lock.lock().unwrap();
            while state.pending.is_empty() && !state.stopping {
                state = cvar.wait(state).unwrap();
            }
            if state.stopping && state.pending.is_empty() {
                return;
            }
            state.pending.pop_front()
        };

        let Some(job) = job else {
            continue;
        };

        let decoded = image::decode_file(&job.path, job.max_dim_px).ok();

        let notify = {
            let mut state = lock.lock().unwrap();
            if state.stopping || state.completed.len() >= COMPLETED_MAX {
                state.in_flight.remove(&job.key_hash);
                continue;
            }
            state.completed.push_back(CompletedImage {
                key_hash: job.key_hash,
                image: decoded,
            });
            state.on_ready.clone()
        };

        if let Some(cb) = notify {
            cb();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    #[test]
    fn async_loader_decodes_webp_and_fires_wake_callback() {
        let webp_1x1: [u8; 34] = [
            0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4c, 0x0d, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x10, 0x07, 0x10, 0x11,
            0x11, 0x88, 0x88, 0xfe, 0x07, 0x00,
        ];
        let path = std::env::temp_dir().join("mani_async_loader_test.webp");
        std::fs::write(&path, webp_1x1).unwrap();

        let woken = Arc::new(AtomicBool::new(false));
        let woken_clone = Arc::clone(&woken);

        let loader = AsyncImageLoader::new(LoaderOptions {
            worker_count: 1,
            on_ready: Some(Arc::new(move || {
                woken_clone.store(true, Ordering::Release);
            })),
        });

        assert!(loader.request(42, &path, 0));
        assert!(!loader.request(42, &path, 0));

        let mut results = Vec::new();
        for _ in 0..200 {
            results = loader.poll_completed(4);
            if !results.is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        let _ = std::fs::remove_file(&path);

        assert_eq!(results.len(), 1);
        assert!(woken.load(Ordering::Acquire));
        assert_eq!(results[0].key_hash, 42);
        let img = results[0].image.as_ref().unwrap();
        assert_eq!(img.width, 1);
        assert_eq!(img.height, 1);
    }
}
