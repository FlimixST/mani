use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use crate::error::CoreError;
use crate::image::{ImageData, decode_file_resized};

pub const DEFAULT_WORKERS: usize = 4;
pub const MIN_WORKERS: usize = 1;
pub const MAX_WORKERS: usize = 32;

pub const DEFAULT_QUEUE_CAPACITY: usize = 256;
pub const MIN_QUEUE_CAPACITY: usize = 1;
pub const MAX_QUEUE_CAPACITY: usize = 4096;

pub const DEFAULT_COMPLETED_CAPACITY: usize = 256;
pub const MIN_COMPLETED_CAPACITY: usize = 1;
pub const MAX_COMPLETED_CAPACITY: usize = 4096;

const _: () = {
    assert!(MIN_WORKERS <= DEFAULT_WORKERS && DEFAULT_WORKERS <= MAX_WORKERS);
    assert!(
        MIN_QUEUE_CAPACITY <= DEFAULT_QUEUE_CAPACITY
            && DEFAULT_QUEUE_CAPACITY <= MAX_QUEUE_CAPACITY
    );
    assert!(
        MIN_COMPLETED_CAPACITY <= DEFAULT_COMPLETED_CAPACITY
            && DEFAULT_COMPLETED_CAPACITY <= MAX_COMPLETED_CAPACITY
    );
};

type WakeCallback = Arc<dyn Fn() + Send + Sync>;

/// Caller-defined key used to deduplicate and correlate async image load requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageLoadKey(pub u64);

impl ImageLoadKey {
    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Outcome of a single off-thread image decode request.
#[derive(Debug)]
pub struct LoadRequestResult {
    pub key: ImageLoadKey,
    pub path: PathBuf,
    pub result: Result<ImageData, CoreError>,
}

/// Result of submitting a decode request to [`AsyncImageLoader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadSubmitStatus {
    Queued,
    AlreadyInFlight,
    QueueFull,
    ShuttingDown,
}

/// Bounded worker pool and queue capacities for [`AsyncImageLoader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsyncImageLoaderConfig {
    pub workers: usize,
    pub queue_capacity: usize,
    pub completed_capacity: usize,
}

impl Default for AsyncImageLoaderConfig {
    fn default() -> Self {
        Self {
            workers: DEFAULT_WORKERS,
            queue_capacity: DEFAULT_QUEUE_CAPACITY,
            completed_capacity: DEFAULT_COMPLETED_CAPACITY,
        }
    }
}

impl AsyncImageLoaderConfig {
    fn clamped(self) -> Self {
        Self {
            workers: self.workers.clamp(MIN_WORKERS, MAX_WORKERS),
            queue_capacity: self
                .queue_capacity
                .clamp(MIN_QUEUE_CAPACITY, MAX_QUEUE_CAPACITY),
            completed_capacity: self
                .completed_capacity
                .clamp(MIN_COMPLETED_CAPACITY, MAX_COMPLETED_CAPACITY),
        }
    }
}

struct PendingRequest {
    key: ImageLoadKey,
    path: PathBuf,
    max_dim: Option<u32>,
}

struct LoaderState {
    pending: VecDeque<PendingRequest>,
    in_flight: HashSet<ImageLoadKey>,
    completed: VecDeque<LoadRequestResult>,
    shutting_down: bool,
    wake_callback: Option<WakeCallback>,
}

struct SharedLoader {
    state: Mutex<LoaderState>,
    work_available: Condvar,
    queue_capacity: usize,
    completed_capacity: usize,
}

/// Bounded background thread pool that decodes images off the UI thread.
pub struct AsyncImageLoader {
    shared: Arc<SharedLoader>,
    workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for AsyncImageLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = lock_state(&self.shared.state);
        f.debug_struct("AsyncImageLoader")
            .field("workers", &self.workers.len())
            .field("queue_capacity", &self.shared.queue_capacity)
            .field("completed_capacity", &self.shared.completed_capacity)
            .field("pending", &state.pending.len())
            .field("in_flight", &state.in_flight.len())
            .field("completed", &state.completed.len())
            .field("shutting_down", &state.shutting_down)
            .finish()
    }
}

impl Default for AsyncImageLoader {
    fn default() -> Self {
        Self::new(AsyncImageLoaderConfig::default())
    }
}

impl AsyncImageLoader {
    pub fn new(config: AsyncImageLoaderConfig) -> Self {
        Self::build(config, None)
    }

    /// Creates a loader that invokes `wake_callback` on a worker thread after each decode finishes.
    pub fn with_wake(config: AsyncImageLoaderConfig, wake_callback: WakeCallback) -> Self {
        Self::build(config, Some(wake_callback))
    }

    fn build(config: AsyncImageLoaderConfig, wake_callback: Option<WakeCallback>) -> Self {
        let clamped = config.clamped();
        let shared = Arc::new(SharedLoader {
            state: Mutex::new(LoaderState {
                pending: VecDeque::with_capacity(clamped.queue_capacity),
                in_flight: HashSet::with_capacity(clamped.queue_capacity),
                completed: VecDeque::with_capacity(clamped.completed_capacity),
                shutting_down: false,
                wake_callback,
            }),
            work_available: Condvar::new(),
            queue_capacity: clamped.queue_capacity,
            completed_capacity: clamped.completed_capacity,
        });

        let mut workers = Vec::with_capacity(clamped.workers);
        for index in 0..clamped.workers {
            let shared_worker = Arc::clone(&shared);
            let builder = thread::Builder::new().name(format!("mani-img-{index}"));
            if let Ok(handle) = builder.spawn(move || worker_loop(&shared_worker)) {
                workers.push(handle);
            }
        }

        Self { shared, workers }
    }

    /// Replaces or clears the wake callback invoked when a decode finishes.
    pub fn set_wake_callback(&self, wake_callback: Option<WakeCallback>) {
        let mut state = lock_state(&self.shared.state);
        state.wake_callback = wake_callback;
    }

    /// Queues an off-thread decode for `path` unless `key` is already in flight or the queue is full.
    #[must_use]
    pub fn request(&self, key: ImageLoadKey, path: PathBuf) -> LoadSubmitStatus {
        self.request_resized(key, path, None)
    }

    /// Queues an off-thread decode for `path`, scaling down to fit within `max_dim` on the worker thread.
    #[must_use]
    pub fn request_resized(
        &self,
        key: ImageLoadKey,
        path: PathBuf,
        max_dim: Option<u32>,
    ) -> LoadSubmitStatus {
        let mut state = lock_state(&self.shared.state);
        if state.shutting_down {
            return LoadSubmitStatus::ShuttingDown;
        }
        if state.in_flight.contains(&key) {
            return LoadSubmitStatus::AlreadyInFlight;
        }
        if state.pending.len() >= self.shared.queue_capacity {
            return LoadSubmitStatus::QueueFull;
        }

        state.in_flight.insert(key);
        state
            .pending
            .push_back(PendingRequest { key, path, max_dim });
        self.shared.work_available.notify_one();
        LoadSubmitStatus::Queued
    }

    /// Appends all completed results into `out` so callers can reuse a scratch buffer across frames.
    pub fn drain_completed(&self, out: &mut Vec<LoadRequestResult>) {
        let mut state = lock_state(&self.shared.state);
        out.extend(state.completed.drain(..));
    }

    /// Signals all workers to exit and rejects new requests.
    pub fn shutdown(&self) {
        let mut state = lock_state(&self.shared.state);
        state.shutting_down = true;
        state.pending.clear();
        self.shared.work_available.notify_all();
    }

    pub fn pending_count(&self) -> usize {
        lock_state(&self.shared.state).pending.len()
    }

    pub fn in_flight_count(&self) -> usize {
        lock_state(&self.shared.state).in_flight.len()
    }

    pub fn completed_count(&self) -> usize {
        lock_state(&self.shared.state).completed.len()
    }
}

impl Drop for AsyncImageLoader {
    fn drop(&mut self) {
        self.shutdown();
        for handle in self.workers.drain(..) {
            // Worker panics cannot be propagated from Drop.
            let _ = handle.join();
        }
    }
}

fn lock_state(mutex: &Mutex<LoaderState>) -> std::sync::MutexGuard<'_, LoaderState> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn worker_loop(shared: &SharedLoader) {
    // Runs until shutdown is signaled via the condition variable.
    loop {
        let request = {
            let mut state = lock_state(&shared.state);
            while state.pending.is_empty() && !state.shutting_down {
                state = shared
                    .work_available
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if state.shutting_down {
                return;
            }
            state.pending.pop_front()
        };

        let Some(request) = request else {
            continue;
        };

        let result = decode_file_resized(&request.path, request.max_dim);

        let wake = {
            let mut state = lock_state(&shared.state);
            state.in_flight.remove(&request.key);
            if state.shutting_down {
                return;
            }
            while state.completed.len() >= shared.completed_capacity {
                state.completed.pop_front();
            }
            state.completed.push_back(LoadRequestResult {
                key: request.key,
                path: request.path,
                result,
            });
            state.wake_callback.as_ref().map(Arc::clone)
        };

        if let Some(callback) = wake {
            callback();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::*;

    fn write_test_png(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("mani_async_loader_tests");
        let create_res = std::fs::create_dir_all(&dir);
        assert!(create_res.is_ok(), "failed to create temp test dir");

        let path = dir.join(format!("{name}_{}.png", std::process::id()));
        let mut img = image::RgbaImage::new(2, 2);
        for pixel in img.pixels_mut() {
            *pixel = image::Rgba([64, 128, 192, 255]);
        }
        let save_res = img.save(&path);
        assert!(save_res.is_ok(), "failed to save test png");
        path
    }

    fn wait_for_completed(
        loader: &AsyncImageLoader,
        expected_count: usize,
        out: &mut Vec<LoadRequestResult>,
    ) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while out.len() < expected_count && Instant::now() < deadline {
            loader.drain_completed(out);
            if out.len() < expected_count {
                thread::sleep(Duration::from_millis(5));
            }
        }
    }

    #[test]
    fn decodes_image_off_thread_and_fires_wake_callback() {
        let path = write_test_png("decode_ok");
        let wake_count = Arc::new(AtomicUsize::new(0));
        let wake_counter = Arc::clone(&wake_count);

        let loader = AsyncImageLoader::with_wake(
            AsyncImageLoaderConfig {
                workers: 2,
                queue_capacity: 16,
                completed_capacity: 16,
            },
            Arc::new(move || {
                wake_counter.fetch_add(1, Ordering::SeqCst);
            }),
        );

        let status = loader.request(ImageLoadKey::new(7), path.clone());
        assert_eq!(status, LoadSubmitStatus::Queued);

        let mut results = Vec::new();
        wait_for_completed(&loader, 1, &mut results);

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].key, ImageLoadKey::new(7));
        assert_eq!(results[0].path, path);
        match &results[0].result {
            Ok(img) => {
                assert_eq!((img.width, img.height), (2, 2));
                assert_eq!(&img.rgba[0..4], &[64, 128, 192, 255]);
            }
            Err(err) => panic!("expected successful decode, got error: {err}"),
        }
        assert!(wake_count.load(Ordering::SeqCst) >= 1);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn reports_io_error_for_missing_file() {
        let missing =
            std::env::temp_dir().join(format!("mani_nonexistent_{}.png", std::process::id()));
        let loader = AsyncImageLoader::new(AsyncImageLoaderConfig {
            workers: 1,
            queue_capacity: 8,
            completed_capacity: 8,
        });

        let status = loader.request(ImageLoadKey::new(99), missing.clone());
        assert_eq!(status, LoadSubmitStatus::Queued);

        let mut results = Vec::new();
        wait_for_completed(&loader, 1, &mut results);

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].key, ImageLoadKey::new(99));
        assert!(matches!(results[0].result, Err(CoreError::Io(_))));
    }

    #[test]
    fn rejects_duplicate_and_full_queue_on_request() {
        let shared = Arc::new(SharedLoader {
            state: Mutex::new(LoaderState {
                pending: VecDeque::with_capacity(2),
                in_flight: HashSet::with_capacity(2),
                completed: VecDeque::with_capacity(2),
                shutting_down: false,
                wake_callback: None,
            }),
            work_available: Condvar::new(),
            queue_capacity: 2,
            completed_capacity: 2,
        });
        // Loader with no workers allows deterministic testing of queue full and dedup states.
        let loader = AsyncImageLoader {
            shared,
            workers: Vec::new(),
        };

        assert_eq!(
            loader.request(ImageLoadKey::new(1), PathBuf::from("one.png")),
            LoadSubmitStatus::Queued
        );
        assert_eq!(
            loader.request(ImageLoadKey::new(1), PathBuf::from("one.png")),
            LoadSubmitStatus::AlreadyInFlight
        );
        assert_eq!(
            loader.request(ImageLoadKey::new(2), PathBuf::from("two.png")),
            LoadSubmitStatus::Queued
        );
        assert_eq!(
            loader.request(ImageLoadKey::new(3), PathBuf::from("three.png")),
            LoadSubmitStatus::QueueFull
        );

        loader.shutdown();
        assert_eq!(
            loader.request(ImageLoadKey::new(4), PathBuf::from("four.png")),
            LoadSubmitStatus::ShuttingDown
        );
    }

    #[test]
    fn resizes_image_off_thread_when_max_dim_is_set() {
        let dir = std::env::temp_dir().join("mani_async_loader_tests");
        assert!(std::fs::create_dir_all(&dir).is_ok());
        let path = dir.join(format!("resize_{}.png", std::process::id()));
        let img = image::RgbaImage::from_pixel(16, 8, image::Rgba([20, 40, 60, 255]));
        assert!(img.save(&path).is_ok());

        let loader = AsyncImageLoader::new(AsyncImageLoaderConfig {
            workers: 1,
            queue_capacity: 8,
            completed_capacity: 8,
        });
        assert_eq!(
            loader.request_resized(ImageLoadKey::new(9), path.clone(), Some(4)),
            LoadSubmitStatus::Queued
        );

        let mut results = Vec::new();
        wait_for_completed(&loader, 1, &mut results);
        assert_eq!(results.len(), 1);
        match &results[0].result {
            Ok(data) => assert_eq!((data.width, data.height), (4, 2)),
            Err(err) => panic!("expected resized image, got error: {err}"),
        }

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn drops_cleanly_with_pending_work() {
        let missing = PathBuf::from("/nonexistent/mani_drop_test.png");
        let loader = AsyncImageLoader::new(AsyncImageLoaderConfig {
            workers: 2,
            queue_capacity: 32,
            completed_capacity: 32,
        });
        for idx in 0..16u64 {
            let _ = loader.request(ImageLoadKey::new(idx), missing.clone());
        }
        drop(loader);
    }
}
