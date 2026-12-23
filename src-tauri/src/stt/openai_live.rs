//! OpenAI streaming transcription. A channel sends speech only, with its own VAD and socket.
//! The key is provisioned by fnox at process startup and never crosses the Tauri bridge.
use super::gemini_live::{LiveEvent, LiveInput};
use super::vad::{AdaptiveRmsVad, SileroVadGgml, VadScorer};
use crate::config::settings::{AppSettings, OpenaiDelay};
use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Duration,
};
use tokio::{
    net::TcpStream,
    sync::mpsc,
    time::{Instant, timeout},
};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream,
    tungstenite::{Message, client::IntoClientRequest, http::HeaderValue},
};

const KEY_NAME: &str = "OPENCLUELY_OPENAI_API_KEY";
const ENDPOINT: &str = "wss://api.openai.com/v1/realtime?intent=transcription";
const MISSING: &str =
    "OpenAI voice is off. Configure the dedicated key in fnox and reopen OpenCluely Calls.";
const NETWORK: &str =
    "OpenAI transcription disconnected. Check the connection and restart listening.";
const REJECTED: &str =
    "OpenAI rejected the transcription key or model access. Check the API project.";
const QUOTA: &str = "OpenAI transcription limit reached. Check the linked API organization's credits and rate limits.";
const VAD_FRAME: usize = 512; // 32 ms at 16 kHz
static KEY: OnceLock<String> = OnceLock::new();
type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;
type Result<T> = std::result::Result<T, &'static str>;

pub fn init_credential() {
    if let Ok(key) = std::env::var(KEY_NAME) {
        // SAFETY: called before Tauri, its worker threads, WebView or any subprocess starts.
        unsafe {
            std::env::remove_var(KEY_NAME);
        }
        if !key.trim().is_empty() {
            let _ = KEY.set(key);
        }
    }
}

pub fn configured() -> bool {
    KEY.get().is_some()
}

#[derive(Clone)]
pub struct Config {
    delay: OpenaiDelay,
    live: bool,
    silence: Duration,
    model_path: PathBuf,
}

impl Config {
    pub fn new(settings: &AppSettings, models: &Path) -> std::result::Result<Self, String> {
        if !configured() {
            return Err(MISSING.into());
        }
        Ok(Self::for_settings(settings, models))
    }

    fn for_settings(settings: &AppSettings, models: &Path) -> Self {
        Self {
            live: settings.live_captions,
            delay: settings.openai_delay,
            silence: Duration::from_millis(settings.vad_silence_ms.clamp(400, 3200) as u64),
            model_path: models.join("ggml-silero-v5.1.2.bin"),
        }
    }

    fn setup(&self) -> Value {
        json!({"type":"session.update","session":{"type":"transcription","audio":{"input":{
            "format":{"type":"audio/pcm","rate":24000},
            "turn_detection":null,
            "transcription":{"model":"gpt-live-transcribe","languages":["pt","en"],"delay":self.delay}
        }}}})
    }
}

// Each group of 2 samples becomes 3. Carry the previous sample across packet boundaries.
fn pcm24k(samples: &[f32], previous: &mut Option<f32>) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 3);
    for pair in samples.chunks_exact(2) {
        let (a, b) = (pair[0], pair[1]);
        let prev = previous.unwrap_or(a);
        for sample in [(prev + 2.0 * a) / 3.0, (2.0 * a + b) / 3.0, b] {
            out.extend_from_slice(
                &((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes(),
            );
        }
        *previous = Some(b);
    }
    out
}

#[derive(Debug)]
enum Packet {
    Audio(Vec<u8>),
    Commit,
}

struct VoiceGate {
    vad: Box<dyn VadScorer>,
    silence: Duration,
    incoming: VecDeque<f32>,
    pre_roll: VecDeque<f32>,
    pending: Vec<f32>,
    previous: Option<f32>,
    frames: u32,
    quiet: u32,
    last_frame: Instant,
}

impl VoiceGate {
    fn new(cfg: &Config) -> Self {
        let vad: Box<dyn VadScorer> = match SileroVadGgml::try_load(&cfg.model_path) {
            Ok(v) => Box::new(v),
            Err(_) => Box::new(AdaptiveRmsVad::default()),
        };
        Self {
            vad,
            silence: cfg.silence,
            incoming: VecDeque::new(),
            pre_roll: VecDeque::new(),
            pending: vec![],
            previous: None,
            frames: 0,
            quiet: 0,
            last_frame: Instant::now(),
        }
    }

    fn push(&mut self, audio: Vec<f32>) -> Vec<Packet> {
        let mut out = vec![];
        self.incoming.extend(audio);
        while self.incoming.len() >= VAD_FRAME {
            let frame: Vec<_> = self.incoming.drain(..VAD_FRAME).collect();
            self.last_frame = Instant::now();
            let voice = self.vad.speech_probability(&frame) >= 0.42;
            if self.frames == 0 {
                if !voice {
                    if self.pre_roll.len() >= 8 * VAD_FRAME {
                        self.pre_roll.drain(..VAD_FRAME);
                    }
                    self.pre_roll.extend(frame);
                    continue;
                }
                self.pending.extend(self.pre_roll.drain(..));
            }
            self.frames += 1;
            self.quiet = if voice { 0 } else { self.quiet + 1 };
            self.pending.extend(frame);
            if self.quiet * Duration::from_millis(32) >= self.silence || self.frames >= 938 {
                self.commit(&mut out);
            } else if self.pending.len() >= 3 * VAD_FRAME {
                self.flush(&mut out);
            }
        }
        out
    }

    fn flush(&mut self, out: &mut Vec<Packet>) {
        if !self.pending.is_empty() {
            out.push(Packet::Audio(pcm24k(&self.pending, &mut self.previous)));
            self.pending.clear();
        }
    }

    fn commit(&mut self, out: &mut Vec<Packet>) {
        if self.frames == 0 {
            return;
        }
        // Ensure a short word at startup can be committed even if the user immediately stops.
        if self.frames < 4 {
            self.pending.resize(
                self.pending.len() + (4 - self.frames) as usize * VAD_FRAME,
                0.0,
            );
        }
        self.flush(out);
        out.push(Packet::Commit);
        self.frames = 0;
        self.quiet = 0;
        self.previous = None;
    }

    fn finish(&mut self) -> Vec<Packet> {
        let mut out = vec![];
        if self.frames > 0 {
            self.pending.extend(self.incoming.drain(..));
            if !self.pending.len().is_multiple_of(2) {
                self.pending.push(0.0);
            }
            self.commit(&mut out);
        }
        self.incoming.clear();
        self.pre_roll.clear();
        self.vad.reset();
        out
    }

    // WASAPI loopback can stop producing frames altogether when the remote side goes quiet.
    fn idle(&mut self) -> Vec<Packet> {
        if self.last_frame.elapsed() + self.quiet * Duration::from_millis(32) >= self.silence
            && (self.frames > 0 || !self.pre_roll.is_empty() || !self.incoming.is_empty())
        {
            return self.finish();
        }
        vec![]
    }
}

#[derive(Default)]
struct Turns {
    expected: VecDeque<Instant>,
    order: VecDeque<String>,
    partial: HashMap<String, String>,
    finals: HashMap<String, String>,
}

fn api_failure(error: &Value) -> &'static str {
    match error["code"].as_str().unwrap_or_default() {
        "invalid_api_key" | "model_not_found" | "permission_denied" | "invalid_model" => REJECTED,
        "rate_limit_exceeded"
        | "insufficient_quota"
        | "credit_balance_exhausted"
        | "billing_hard_limit_reached" => QUOTA,
        _ => {
            "OpenAI could not transcribe this audio. Check the model, API permissions and connection."
        }
    }
}

impl Turns {
    // Deltas can arrive before the commit. Finals can arrive in any order.
    fn receive(
        &mut self,
        event: &Value,
        live: bool,
        emit: &mut impl FnMut(LiveEvent),
    ) -> Result<()> {
        let id = event["item_id"].as_str().unwrap_or_default();
        match event["type"].as_str().unwrap_or_default() {
            "error" | "conversation.item.input_audio_transcription.failed" => {
                return Err(api_failure(&event["error"]));
            }
            "input_audio_buffer.committed" if !id.is_empty() => self.order.push_back(id.into()),
            "conversation.item.input_audio_transcription.delta" if live && !id.is_empty() => {
                let text = self.partial.entry(id.into()).or_default();
                text.push_str(event["delta"].as_str().unwrap_or_default());
                if !text.trim().is_empty() {
                    emit(LiveEvent::Caption(text.clone()));
                }
            }
            "conversation.item.input_audio_transcription.completed" if !id.is_empty() => {
                self.partial.remove(id);
                self.finals.insert(
                    id.into(),
                    event["transcript"]
                        .as_str()
                        .unwrap_or_default()
                        .trim()
                        .into(),
                );
            }
            _ => {}
        }
        while let Some(text) = self.order.front().and_then(|id| self.finals.remove(id)) {
            self.order.pop_front();
            self.expected.pop_front();
            if !text.is_empty() {
                emit(LiveEvent::Final(text));
            }
        }
        Ok(())
    }
}

async fn send(ws: &mut Socket, value: Value) -> Result<()> {
    timeout(
        Duration::from_secs(4),
        ws.send(Message::text(value.to_string())),
    )
    .await
    .map_err(|_| NETWORK)?
    .map_err(|_| NETWORK)
}

async fn read_event(ws: &mut Socket) -> Result<Value> {
    match ws.next().await {
        Some(Ok(Message::Text(s))) => serde_json::from_str(&s).map_err(|_| NETWORK),
        Some(Ok(Message::Close(_))) | Some(Err(_)) | None => Err(NETWORK),
        _ => Ok(Value::Null),
    }
}

async fn configure(ws: &mut Socket, cfg: &Config) -> Result<()> {
    send(ws, cfg.setup()).await?;
    loop {
        let event = read_event(ws).await?;
        match event["type"].as_str() {
            Some("session.updated") => return Ok(()),
            Some("error") => return Err(api_failure(&event["error"])),
            _ => {}
        }
    }
}

async fn connect(cfg: &Config) -> Result<Socket> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let mut req = ENDPOINT.into_client_request().map_err(|_| NETWORK)?;
    let key = KEY.get().ok_or(MISSING)?;
    let mut auth = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|_| REJECTED)?;
    auth.set_sensitive(true);
    req.headers_mut().insert("Authorization", auth);
    let (mut ws, _) = tokio_tungstenite::connect_async(req).await.map_err(|err| {
        if let tokio_tungstenite::tungstenite::Error::Http(response) = &err {
            match response.status().as_u16() {
                401 | 403 | 404 => return REJECTED,
                429 => return QUOTA,
                _ => {}
            }
        }
        NETWORK
    })?;
    configure(&mut ws, cfg).await?;
    Ok(ws)
}

// Renew between utterances. Never replay already billed audio after a disconnect.
async fn stream_session(
    mut ws: Socket,
    cfg: &Config,
    gate: &mut VoiceGate,
    input: &mut mpsc::UnboundedReceiver<LiveInput>,
    emit: &mut impl FnMut(LiveEvent),
) -> Result<bool> {
    let start = Instant::now();
    let mut turns = Turns::default();
    let mut tick = tokio::time::interval(Duration::from_millis(80));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut finish = false;
    loop {
        if finish && turns.expected.is_empty() {
            let _ = timeout(Duration::from_millis(200), ws.close(None)).await;
            return Ok(false);
        }
        let idle = turns.expected.is_empty() && gate.frames == 0;
        if idle && start.elapsed() >= Duration::from_secs(50 * 60) {
            return Ok(true);
        }
        let packets = tokio::select! {
            frame = input.recv(), if !finish => match frame {
                Some(LiveInput::Audio(samples)) => gate.push(samples),
                Some(LiveInput::Finish) | None => { finish = true; gate.finish() }
            },
            response = read_event(&mut ws) => {
                match response {
                    Ok(event) => turns.receive(&event, cfg.live, emit)?,
                    Err(_) if idle => return Ok(true),
                    Err(e) => return Err(e),
                }
                continue;
            },
            _ = tick.tick() => {
                if turns.expected.front().is_some_and(|t| t.elapsed()>Duration::from_secs(12)) {
                    return Err(NETWORK);
                }
                gate.idle()
            }
        };
        for packet in packets {
            match packet {
                Packet::Audio(pcm) => {
                    send(
                        &mut ws,
                        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(pcm)}),
                    )
                    .await?
                }
                Packet::Commit => {
                    send(&mut ws, json!({"type":"input_audio_buffer.commit"})).await?;
                    turns.expected.push_back(Instant::now());
                }
            }
        }
    }
}

pub async fn run_stream(
    cfg: Config,
    mut input: mpsc::UnboundedReceiver<LiveInput>,
    mut emit: impl FnMut(LiveEvent),
) {
    let mut gate = VoiceGate::new(&cfg);
    let mut retries = 0;
    loop {
        let started = Instant::now();
        let result = match timeout(Duration::from_secs(8), connect(&cfg)).await {
            Ok(Ok(ws)) => stream_session(ws, &cfg, &mut gate, &mut input, &mut emit).await,
            Ok(Err(reason)) => Err(reason),
            Err(_) => Err(NETWORK),
        };
        match result {
            Ok(false) => return,
            Ok(true) if started.elapsed() >= Duration::from_secs(20) => {
                retries = 0;
            }
            Ok(true) if retries < 2 => {
                retries += 1;
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            Ok(true) => {
                emit(LiveEvent::Fatal(NETWORK.into()));
                return;
            }
            Err(reason) => {
                emit(LiveEvent::Fatal(reason.into()));
                return;
            }
        }
    }
}
