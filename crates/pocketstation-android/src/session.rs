//! Controller session: one resident model, one generation at a time.
//!
//! The engine is created and driven on a dedicated thread. `session_create`
//! returns before the model is loaded, so a multi-second load never blocks the
//! caller and can be cancelled while it runs. Every wait is bounded and every
//! state transition is explicit:
//!
//! ```text
//! LOADING -> READY -> GENERATING -> READY
//!    |         |           |
//!    v         v           v
//!  FAILED   CLOSED      CLOSED
//! ```
//!
//! Events are queued with backpressure: the engine thread blocks instead of
//! dropping tokens, so streaming is never silently lossy. Cancellation is a
//! request id, not a boolean, so a stale cancel cannot abort a later request.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use crate::engine::{Engine, EngineError, EngineFactory, EngineInfo};
use crate::events::Event;

pub const STATE_LOADING: i32 = 1;
pub const STATE_READY: i32 = 2;
pub const STATE_GENERATING: i32 = 3;
pub const STATE_FAILED: i32 = 4;
pub const STATE_CLOSED: i32 = 5;

pub const MAX_PROMPT_BYTES: usize = 1024 * 1024;
pub const MAX_TOKENS_PER_REQUEST: u32 = 4096;
pub const MAX_WORKERS: usize = 16;
const EVENT_CAPACITY: usize = 4096;
/// One base64-encoded token event must stay well below the 96 KiB JNI buffer.
const MAX_TOKEN_CHUNK: usize = 16 * 1024;

/// Cross-thread cancellation state. The native engine polls
/// `cancel_requested` through a C callback, so cancelling never needs a
/// pointer to the engine and cannot race its destruction.
#[derive(Debug, Default)]
pub struct Control {
    closed: AtomicBool,
    current: AtomicU64,
    cancel_target: AtomicU64,
}

impl Control {
    pub fn closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// True when the request currently being generated has been cancelled.
    pub fn cancel_requested(&self) -> bool {
        let current = self.current.load(Ordering::Acquire);
        current != 0 && self.cancel_target.load(Ordering::Acquire) == current
    }

    fn mark_closed(&self) {
        self.closed.store(true, Ordering::Release);
    }
}

#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub model: String,
    pub ctx: u32,
    pub threads: u32,
    pub endpoints: Vec<String>,
    pub tensor_split: Vec<f32>,
    pub baseline: bool,
    pub reuse_prefix: bool,
}

impl SessionConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.model.trim().is_empty() {
            return Err("model path is required".to_owned());
        }
        if !(1..=1_000_000).contains(&self.ctx) {
            return Err(format!("context {} is outside 1..1000000", self.ctx));
        }
        if !(1..=1024).contains(&self.threads) {
            return Err(format!("threads {} is outside 1..1024", self.threads));
        }
        if self.endpoints.len() > MAX_WORKERS {
            return Err(format!(
                "{} workers exceeds the {MAX_WORKERS}-worker limit",
                self.endpoints.len()
            ));
        }
        if self.baseline && !self.endpoints.is_empty() {
            return Err("baseline cannot be combined with worker endpoints".to_owned());
        }
        if !self.baseline && self.endpoints.is_empty() {
            return Err("at least one worker endpoint or baseline is required".to_owned());
        }
        if !self.tensor_split.is_empty() && self.tensor_split.len() != self.endpoints.len() {
            return Err("tensor split needs one value per worker".to_owned());
        }
        for value in &self.tensor_split {
            if !value.is_finite() || *value <= 0.0 {
                return Err("tensor split values must be finite and positive".to_owned());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionError {
    Busy,
    NotReady(i32),
    Closed,
    InvalidArgument(String),
    Spawn(String),
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SessionError::Busy => write!(formatter, "a generation is already running"),
            SessionError::NotReady(state) => {
                write!(formatter, "session is not ready (state {state})")
            }
            SessionError::Closed => write!(formatter, "session is closed"),
            SessionError::InvalidArgument(message) => write!(formatter, "{message}"),
            SessionError::Spawn(message) => {
                write!(formatter, "cannot start the engine thread: {message}")
            }
        }
    }
}

#[derive(Debug)]
pub enum Poll {
    Event(Event),
    Empty,
    Closed,
}

enum Command {
    Generate {
        id: u64,
        prompt: Vec<u8>,
        max_tokens: u32,
    },
    Reset,
    Close,
}

struct EventQueue {
    events: VecDeque<Event>,
    capacity: usize,
    closed: bool,
}

struct Inner {
    state: AtomicI32,
    config: SessionConfig,
    control: Arc<Control>,
    active_request: AtomicU64,
    next_request: AtomicU64,
    commands: Mutex<Option<Sender<Command>>>,
    info: Mutex<Option<EngineInfo>>,
    failure: Mutex<Option<String>>,
    queue: Mutex<EventQueue>,
    wake: Condvar,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}

impl Inner {
    fn state(&self) -> i32 {
        self.state.load(Ordering::Acquire)
    }

    fn set_state(&self, state: i32) {
        self.state.store(state, Ordering::Release);
    }

    fn push_event(&self, event: Event) -> bool {
        let mut queue = lock(&self.queue);
        while queue.events.len() >= queue.capacity && !queue.closed && !self.control.closed() {
            let (guard, _) = self
                .wake
                .wait_timeout(queue, Duration::from_millis(100))
                .unwrap_or_else(|poison| poison.into_inner());
            queue = guard;
        }
        if queue.closed || self.control.closed() {
            return false;
        }
        queue.events.push_back(event);
        self.wake.notify_all();
        true
    }

    fn close_queue(&self) {
        let mut queue = lock(&self.queue);
        queue.closed = true;
        self.wake.notify_all();
    }

    fn poll(&self, timeout: Duration) -> Poll {
        let deadline = Instant::now().checked_add(timeout);
        let mut queue = lock(&self.queue);
        loop {
            if let Some(event) = queue.events.pop_front() {
                self.wake.notify_all();
                return Poll::Event(event);
            }
            if queue.closed {
                return Poll::Closed;
            }
            let now = Instant::now();
            let remaining = match deadline {
                Some(deadline) if deadline > now => deadline - now,
                _ => return Poll::Empty,
            };
            let (guard, _) = self
                .wake
                .wait_timeout(queue, remaining)
                .unwrap_or_else(|poison| poison.into_inner());
            queue = guard;
        }
    }

    fn record_failure(&self, message: String) {
        *lock(&self.failure) = Some(message);
    }

    /// Publish a load failure and close the session in one step. The failure
    /// event, the `FAILED` state and the closed flag must become visible
    /// together: a caller that observes `LOAD_FAILED` and immediately submits a
    /// request must see `Closed`, never `NotReady`.
    fn fail_load(&self, message: String) {
        self.record_failure(message.clone());
        self.set_state(STATE_FAILED);
        let mut queue = lock(&self.queue);
        queue.events.push_back(Event::LoadFailed { message });
        queue.closed = true;
        self.control.mark_closed();
        self.wake.notify_all();
    }
}

#[derive(Clone)]
pub struct Session {
    inner: Arc<Inner>,
}

impl Session {
    pub fn start(
        config: SessionConfig,
        factory: Box<dyn EngineFactory>,
    ) -> Result<Session, SessionError> {
        config.validate().map_err(SessionError::InvalidArgument)?;
        let inner = Arc::new(Inner {
            state: AtomicI32::new(STATE_LOADING),
            config,
            control: Arc::new(Control::default()),
            active_request: AtomicU64::new(0),
            next_request: AtomicU64::new(1),
            commands: Mutex::new(None),
            info: Mutex::new(None),
            failure: Mutex::new(None),
            queue: Mutex::new(EventQueue {
                events: VecDeque::new(),
                capacity: EVENT_CAPACITY,
                closed: false,
            }),
            wake: Condvar::new(),
        });
        let (sender, receiver) = mpsc::channel();
        *lock(&inner.commands) = Some(sender);
        let thread_inner = inner.clone();
        thread::Builder::new()
            .name("ps-engine".to_owned())
            .spawn(move || run(thread_inner, factory, receiver))
            .map_err(|error| {
                inner.set_state(STATE_FAILED);
                inner.close_queue();
                SessionError::Spawn(error.to_string())
            })?;
        Ok(Session { inner })
    }

    pub fn state(&self) -> i32 {
        self.inner.state()
    }

    pub fn info(&self) -> Option<EngineInfo> {
        lock(&self.inner.info).clone()
    }

    pub fn failure(&self) -> Option<String> {
        lock(&self.inner.failure).clone()
    }

    /// Queue one request. Only one request may be in flight; a second call is
    /// rejected with `Busy` rather than queued, so the caller always knows
    /// which request its cancellation affects.
    pub fn generate(&self, prompt: &[u8], max_tokens: u32) -> Result<u64, SessionError> {
        if prompt.is_empty() || prompt.len() > MAX_PROMPT_BYTES {
            return Err(SessionError::InvalidArgument(format!(
                "prompt must be 1..={MAX_PROMPT_BYTES} bytes"
            )));
        }
        if max_tokens == 0 || max_tokens > MAX_TOKENS_PER_REQUEST {
            return Err(SessionError::InvalidArgument(format!(
                "max tokens must be 1..={MAX_TOKENS_PER_REQUEST}"
            )));
        }
        if self.inner.control.closed() {
            return Err(SessionError::Closed);
        }
        let id = self.inner.next_request.fetch_add(1, Ordering::Relaxed);
        // Claim the single in-flight slot before looking at the state: while a
        // generation is running the caller must see Busy, not a state race
        // between GENERATING and a still-visible READY.
        if self
            .inner
            .active_request
            .compare_exchange(0, id, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(SessionError::Busy);
        }
        let state = self.inner.state();
        if state != STATE_READY {
            self.inner.active_request.store(0, Ordering::Release);
            // A failed load leaves no engine behind, so the session is closed to
            // new work even before the flags and queue are finalised.
            if state == STATE_FAILED {
                return Err(SessionError::Closed);
            }
            return Err(SessionError::NotReady(state));
        }
        let sender = lock(&self.inner.commands).clone();
        let Some(sender) = sender else {
            self.inner.active_request.store(0, Ordering::Release);
            return Err(SessionError::Closed);
        };
        let command = Command::Generate {
            id,
            prompt: prompt.to_vec(),
            max_tokens,
        };
        if sender.send(command).is_err() {
            self.inner.active_request.store(0, Ordering::Release);
            return Err(SessionError::Closed);
        }
        Ok(id)
    }

    /// Cancel a specific request. A stale request id has no effect.
    pub fn cancel(&self, request_id: u64) {
        if request_id == 0 {
            return;
        }
        if self.inner.active_request.load(Ordering::Acquire) == request_id {
            self.inner
                .control
                .cancel_target
                .store(request_id, Ordering::Release);
            self.inner.wake.notify_all();
        }
    }

    /// Clear KV memory and the evaluated prefix while keeping weights loaded.
    pub fn reset(&self) -> Result<(), SessionError> {
        if self.inner.control.closed() {
            return Err(SessionError::Closed);
        }
        let state = self.inner.state();
        if state != STATE_READY {
            return Err(SessionError::NotReady(state));
        }
        let sender = lock(&self.inner.commands).clone();
        match sender {
            Some(sender) => sender
                .send(Command::Reset)
                .map_err(|_| SessionError::Closed),
            None => Err(SessionError::Closed),
        }
    }

    pub fn poll(&self, timeout: Duration) -> Poll {
        self.inner.poll(timeout)
    }

    pub fn close(&self) {
        if self.inner.control.closed() {
            return;
        }
        self.inner.control.mark_closed();
        self.inner.control.cancel_target.store(
            self.inner.active_request.load(Ordering::Acquire),
            Ordering::Release,
        );
        if let Some(sender) = lock(&self.inner.commands).clone() {
            let _ = sender.send(Command::Close);
        }
        self.inner.set_state(STATE_CLOSED);
        self.inner.close_queue();
        self.inner.wake.notify_all();
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.close();
    }
}

fn run(inner: Arc<Inner>, factory: Box<dyn EngineFactory>, receiver: Receiver<Command>) {
    if inner.control.closed() {
        return;
    }
    match factory.create(&inner.config, inner.control.clone()) {
        Ok(mut engine) => {
            let info = engine.info();
            *lock(&inner.info) = Some(info.clone());
            if inner.control.closed() {
                return;
            }
            inner.set_state(STATE_READY);
            if !inner.push_event(Event::Ready(info)) {
                return;
            }
            loop {
                match receiver.recv() {
                    Ok(Command::Generate {
                        id,
                        prompt,
                        max_tokens,
                    }) => generate_one(&mut *engine, &inner, id, &prompt, max_tokens),
                    Ok(Command::Reset) => engine.reset(),
                    Ok(Command::Close) | Err(_) => break,
                }
            }
        }
        Err(error) => {
            if inner.control.closed() {
                return;
            }
            // No engine exists, so no further request can be served. Publish
            // the failure event and the closed state together so a caller that
            // reads the event cannot race the closure. The queued failure event
            // is still delivered before `Closed`.
            inner.fail_load(error.message);
        }
    }
    if inner.state() != STATE_FAILED {
        inner.set_state(STATE_CLOSED);
    }
    inner.close_queue();
    inner.wake.notify_all();
}

fn generate_one(
    engine: &mut dyn Engine,
    inner: &Arc<Inner>,
    id: u64,
    prompt: &[u8],
    max_tokens: u32,
) {
    inner.control.current.store(id, Ordering::Release);
    inner.set_state(STATE_GENERATING);
    // The sink owns its handle so it is `'static` and can be passed to the
    // native bridge as a plain trait-object pointer.
    let sink_inner = Arc::clone(inner);
    let mut sink = move |bytes: &[u8]| -> bool {
        if sink_inner.control.closed() || sink_inner.control.cancel_requested() {
            return false;
        }
        // A GGUF may declare an arbitrarily long token string. Split pieces so
        // one event always fits the native/JNI buffer instead of being
        // silently dropped as "buffer too small".
        for chunk in bytes.chunks(MAX_TOKEN_CHUNK) {
            if !sink_inner.push_event(Event::Token {
                request_id: id,
                text: chunk.to_vec(),
            }) {
                return false;
            }
        }
        true
    };
    let outcome = engine.generate(prompt, max_tokens, &mut sink);
    let event = match outcome {
        Ok(result) if result.cancelled || inner.cancelled_or_closed(id) => {
            engine.reset();
            Event::Cancelled {
                request_id: id,
                metrics: result.metrics,
            }
        }
        Ok(result) => Event::Done {
            request_id: id,
            metrics: result.metrics,
        },
        Err(error) => {
            engine.reset();
            Event::Error {
                request_id: id,
                code: error.code,
                message: error.message,
            }
        }
    };
    // Return to READY before the terminal event becomes observable. A caller
    // that polls DONE and immediately submits the next request must not see a
    // stale GENERATING state or a still-active request id.
    inner.control.current.store(0, Ordering::Release);
    inner.active_request.store(0, Ordering::Release);
    if !inner.control.closed() {
        inner.set_state(STATE_READY);
    }
    inner.push_event(event);
}

impl Inner {
    fn cancelled_or_closed(&self, request_id: u64) -> bool {
        self.control.closed()
            || (self.control.current.load(Ordering::Acquire) == request_id
                && self.control.cancel_requested())
    }
}

/// Convenience for the C API: map an `EngineError` without losing its class.
pub fn engine_error(error: EngineError) -> (i32, String) {
    (error.code, error.message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{GenMetrics, GenOutcome};
    use std::sync::atomic::AtomicUsize;

    struct Gate {
        started: Mutex<bool>,
        released: Mutex<bool>,
        wake: Condvar,
    }

    impl Gate {
        fn new() -> Arc<Gate> {
            Arc::new(Gate {
                started: Mutex::new(false),
                released: Mutex::new(false),
                wake: Condvar::new(),
            })
        }

        fn mark_started(&self) {
            *lock(&self.started) = true;
            self.wake.notify_all();
        }

        fn wait_started(&self) {
            let mut started = lock(&self.started);
            while !*started {
                let (guard, _) = self
                    .wake
                    .wait_timeout(started, Duration::from_secs(5))
                    .unwrap();
                started = guard;
            }
        }

        fn release(&self) {
            *lock(&self.released) = true;
            self.wake.notify_all();
        }

        fn wait_released(&self) {
            let mut released = lock(&self.released);
            while !*released {
                let (guard, _) = self
                    .wake
                    .wait_timeout(released, Duration::from_secs(5))
                    .unwrap();
                released = guard;
            }
        }
    }

    struct FakeEngine {
        tokens: Vec<String>,
        control: Arc<Control>,
        gate: Option<Arc<Gate>>,
        resets: Arc<AtomicUsize>,
        fail: Option<String>,
    }

    impl Engine for FakeEngine {
        fn generate(
            &mut self,
            _prompt: &[u8],
            max_tokens: u32,
            sink: &mut crate::engine::TokenCallback,
        ) -> Result<GenOutcome, EngineError> {
            if let Some(message) = &self.fail {
                return Err(EngineError::with_code(5, message.clone()));
            }
            let mut emitted = 0u32;
            for token in &self.tokens {
                if emitted >= max_tokens {
                    break;
                }
                if self.control.cancel_requested() || self.control.closed() {
                    return Ok(GenOutcome {
                        metrics: GenMetrics {
                            output_tokens: emitted,
                            ..Default::default()
                        },
                        cancelled: true,
                    });
                }
                if !sink(token.as_bytes()) {
                    return Ok(GenOutcome {
                        metrics: GenMetrics {
                            output_tokens: emitted,
                            ..Default::default()
                        },
                        cancelled: true,
                    });
                }
                emitted += 1;
                if emitted == 1 {
                    if let Some(gate) = &self.gate {
                        // Hold the request in flight so tests can act while it
                        // is generating without racing the token loop.
                        gate.mark_started();
                        gate.wait_released();
                    }
                }
            }
            Ok(GenOutcome {
                metrics: GenMetrics {
                    prompt_tokens: 5,
                    output_tokens: emitted,
                    ttft_us: 1_000,
                    total_us: 5_000,
                    prefill_us: 700,
                    reuse_reason: "cold_start".to_owned(),
                    ..Default::default()
                },
                cancelled: false,
            })
        }

        fn reset(&mut self) {
            self.resets.fetch_add(1, Ordering::Relaxed);
        }

        fn info(&self) -> EngineInfo {
            EngineInfo {
                model_bytes: 1024,
                params: 64,
                context: 128,
                reuse_active: true,
                load_ms: 3.0,
                allocations: vec![("RPC0".to_owned(), 512)],
                layers: vec![("RPC0".to_owned(), 1)],
            }
        }
    }

    struct FakeFactory {
        tokens: Vec<String>,
        gate: Option<Arc<Gate>>,
        resets: Arc<AtomicUsize>,
        fail: Option<String>,
    }

    impl EngineFactory for FakeFactory {
        fn create(
            &self,
            _config: &SessionConfig,
            control: Arc<Control>,
        ) -> Result<Box<dyn Engine>, EngineError> {
            if let Some(message) = &self.fail {
                return Err(EngineError::new(message.clone()));
            }
            Ok(Box::new(FakeEngine {
                tokens: self.tokens.clone(),
                control,
                gate: self.gate.clone(),
                resets: self.resets.clone(),
                fail: None,
            }))
        }
    }

    fn config() -> SessionConfig {
        SessionConfig {
            model: "/tmp/model.gguf".to_owned(),
            ctx: 128,
            threads: 2,
            endpoints: vec!["127.0.0.1:50052".to_owned()],
            tensor_split: vec![1.0],
            baseline: false,
            reuse_prefix: true,
        }
    }

    fn tokens() -> Vec<String> {
        vec!["alpha".to_owned(), "beta".to_owned(), "gamma".to_owned()]
    }

    fn factory(tokens: Vec<String>) -> Box<dyn EngineFactory> {
        Box::new(FakeFactory {
            tokens,
            gate: None,
            resets: Arc::new(AtomicUsize::new(0)),
            fail: None,
        })
    }

    fn wait_ready(session: &Session) -> EngineInfo {
        match session.poll(Duration::from_secs(5)) {
            Poll::Event(Event::Ready(info)) => info,
            other => panic!("expected READY, got {other:?}"),
        }
    }

    fn collect_tokens(session: &Session, request: u64) -> (Vec<String>, bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut text = Vec::new();
        let mut finished = false;
        while Instant::now() < deadline {
            match session.poll(Duration::from_millis(500)) {
                Poll::Event(Event::Token {
                    request_id,
                    text: bytes,
                }) => {
                    assert_eq!(request_id, request);
                    text.push(String::from_utf8(bytes).unwrap());
                }
                Poll::Event(Event::Done { request_id, .. }) => {
                    assert_eq!(request_id, request);
                    finished = true;
                    break;
                }
                Poll::Event(Event::Cancelled { request_id, .. }) => {
                    assert_eq!(request_id, request);
                    finished = false;
                    break;
                }
                Poll::Event(Event::Error { message, .. }) => panic!("unexpected error {message}"),
                Poll::Event(other) => panic!("unexpected event {other:?}"),
                Poll::Empty => continue,
                Poll::Closed => break,
            }
        }
        (text, finished)
    }

    #[test]
    fn loads_and_streams_tokens_in_order() {
        let session = Session::start(config(), factory(tokens())).expect("start");
        let info = wait_ready(&session);
        assert_eq!(info.model_bytes, 1024);
        assert_eq!(session.state(), STATE_READY);
        let request = session.generate(b"hello", 8).expect("generate");
        let (text, done) = collect_tokens(&session, request);
        assert!(done);
        assert_eq!(text, tokens());
        assert_eq!(session.state(), STATE_READY);
    }

    #[test]
    fn rejects_a_second_concurrent_request() {
        let gate = Gate::new();
        let resets = Arc::new(AtomicUsize::new(0));
        let factory: Box<dyn EngineFactory> = Box::new(FakeFactory {
            tokens: tokens(),
            gate: Some(gate.clone()),
            resets,
            fail: None,
        });
        let session = Session::start(config(), factory).expect("start");
        wait_ready(&session);
        let request = session.generate(b"hello", 8).expect("generate");
        gate.wait_started();
        assert_eq!(
            session.generate(b"again", 8),
            Err(SessionError::Busy),
            "a second request must be rejected while one is generating"
        );
        gate.release();
        let (text, done) = collect_tokens(&session, request);
        assert!(done);
        assert_eq!(text.len(), 3);
    }

    #[test]
    fn cancellation_reports_cancelled_and_resets() {
        let gate = Gate::new();
        let resets = Arc::new(AtomicUsize::new(0));
        let factory: Box<dyn EngineFactory> = Box::new(FakeFactory {
            tokens: vec!["one".to_owned(); 64],
            gate: Some(gate.clone()),
            resets: resets.clone(),
            fail: None,
        });
        let session = Session::start(config(), factory).expect("start");
        wait_ready(&session);
        let request = session.generate(b"hello", 64).expect("generate");
        // The fake emits one token and then blocks until released, so the
        // cancel below is guaranteed to arrive while the request is in flight.
        match session.poll(Duration::from_secs(5)) {
            Poll::Event(Event::Token { .. }) => {}
            other => panic!("expected a token, got {other:?}"),
        }
        gate.wait_started();
        session.cancel(request);
        gate.release();
        let (_text, done) = collect_tokens(&session, request);
        assert!(!done, "cancellation must not be reported as completion");
        assert!(resets.load(Ordering::Relaxed) >= 1);
        assert_eq!(session.state(), STATE_READY);
    }

    #[test]
    fn stale_cancel_does_not_affect_the_next_request() {
        let session = Session::start(config(), factory(tokens())).expect("start");
        wait_ready(&session);
        let first = session.generate(b"one", 8).expect("first");
        let (_text, done) = collect_tokens(&session, first);
        assert!(done);
        session.cancel(first);
        let second = session.generate(b"two", 8).expect("second");
        let (text, done) = collect_tokens(&session, second);
        assert!(done);
        assert_eq!(text.len(), 3);
    }

    #[test]
    fn load_failure_is_reported_and_closes_the_queue() {
        let factory: Box<dyn EngineFactory> = Box::new(FakeFactory {
            tokens: Vec::new(),
            gate: None,
            resets: Arc::new(AtomicUsize::new(0)),
            fail: Some("model is unreadable".to_owned()),
        });
        let session = Session::start(config(), factory).expect("start");
        match session.poll(Duration::from_secs(5)) {
            Poll::Event(Event::LoadFailed { message }) => {
                assert_eq!(message, "model is unreadable")
            }
            other => panic!("expected LOAD_FAILED, got {other:?}"),
        }
        assert_eq!(session.state(), STATE_FAILED);
        assert_eq!(session.failure().as_deref(), Some("model is unreadable"));
        assert!(matches!(
            session.generate(b"x", 1),
            Err(SessionError::Closed)
        ));
    }

    #[test]
    fn validates_arguments_before_touching_the_engine() {
        let session = Session::start(config(), factory(tokens())).expect("start");
        wait_ready(&session);
        assert!(matches!(
            session.generate(b"", 1),
            Err(SessionError::InvalidArgument(_))
        ));
        assert!(matches!(
            session.generate(b"x", 0),
            Err(SessionError::InvalidArgument(_))
        ));
        assert!(matches!(
            session.generate(b"x", MAX_TOKENS_PER_REQUEST + 1),
            Err(SessionError::InvalidArgument(_))
        ));
        assert!(matches!(
            Session::start(
                SessionConfig {
                    endpoints: Vec::new(),
                    baseline: false,
                    ..config()
                },
                factory(tokens())
            ),
            Err(SessionError::InvalidArgument(_))
        ));
    }

    #[test]
    fn close_is_idempotent_and_wakes_a_blocked_poll() {
        let session = Session::start(config(), factory(tokens())).expect("start");
        wait_ready(&session);
        let poller = session.clone();
        let handle = thread::spawn(move || match poller.poll(Duration::from_secs(30)) {
            Poll::Closed | Poll::Empty => true,
            Poll::Event(_) => false,
        });
        thread::sleep(Duration::from_millis(50));
        session.close();
        session.close();
        assert!(handle.join().expect("poller"));
        assert_eq!(session.state(), STATE_CLOSED);
        assert!(matches!(session.poll(Duration::ZERO), Poll::Closed));
        assert!(matches!(
            session.generate(b"x", 1),
            Err(SessionError::Closed)
        ));
    }

    #[test]
    fn reset_is_forwarded_to_the_engine() {
        let resets = Arc::new(AtomicUsize::new(0));
        let factory: Box<dyn EngineFactory> = Box::new(FakeFactory {
            tokens: tokens(),
            gate: None,
            resets: resets.clone(),
            fail: None,
        });
        let session = Session::start(config(), factory).expect("start");
        wait_ready(&session);
        session.reset().expect("reset");
        let deadline = Instant::now() + Duration::from_secs(5);
        while resets.load(Ordering::Relaxed) == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(resets.load(Ordering::Relaxed), 1);
    }
}
