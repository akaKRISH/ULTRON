// WebSocket wire protocol (v1). Mirror of src/jarvis/protocol.py — change both together.
// A pytest (test_protocol_parity_with_typescript) asserts the `type: '…'` literals here match the core.

export type AgentState = 'idle' | 'thinking' | 'acting' | 'awaiting_approval' | 'error';
export type PrivacyMode = 'local' | 'hybrid' | 'cloud';
export type Tier = 0 | 1 | 2 | 3;

export type ThemeId = 'ion' | 'holographic' | 'sovereign';

export interface AudioDevice {
  id: string;
  name: string;
  kind: 'input' | 'output';
  index: number;
  is_default: boolean;
  channels: number;
  sample_rate: number;
  host_api: string;
}

export interface Settings {
  onboarding_complete: boolean;
  assistant_name: string;
  privacy_mode: PrivacyMode;
  routing: { mode: 'auto' | 'manual'; order: string[]; manual_provider: string | null };
  models: Record<string, string | null>;
  voice: { speak: boolean; auto_send: boolean; quiet_ms: number; wake_word: boolean; wake_sensitivity: number; wake_keys: string;
    wake_ack: boolean; wake_reply: string; wake_aliases: string[];
    stt_model: string; corrections: Record<string, string>; trained_at: string | null; tts_voice: string; wake_listen: boolean;
    listen_window_s: number; listen_pause_s: number;
    stt_engine: string; stt_cloud_model: string; tts_engine: string; tts_cloud_model: string; tts_cloud_voice: string;
    tts_rate?: number; input_device?: string; output_device?: string; barge_in?: boolean; browser_tts_fallback?: boolean };
  background?: { keep_running: boolean; start_at_login: boolean };
  max_steps: number;
  autonomy: 'guarded' | 'trusted';
  theme: ThemeId;
  email: { address: string; imap_host: string; imap_port: number; smtp_host: string; smtp_port: number };
  mcp_servers: Record<string, McpServerConfig | null>;
  custom_providers: Record<string, { label: string; base_url: string; needs_key?: boolean } | null>;
}

export type McpServerConfig =
  | { command: string; args?: string[]; env?: Record<string, string> }
  | { url: string; headers?: Record<string, string> };

export interface TrainingResult {
  sentences: number; skipped: number; model: string; models: { name: string; accuracy: number }[];
  aliases: string[]; corrections: Record<string, string>; before: number; after: number;
  name_sentences?: number; name_recognised?: number; name_total?: number;
}

export interface VoiceTraining {
  state: 'reading' | 'evaluating' | 'done' | 'cancelled' | 'unavailable' | 'failed';
  index: number; total: number; sentence: string; heard?: string; note?: string; accepted?: boolean; result?: TrainingResult;
}

export interface CalibrationItem { text: string; recognised: boolean; alias: string }

export interface ToolInfo { name: string; description: string; tier: Tier; module: string }

export interface StartupStatus {
  supported: boolean;
  enabled: boolean;
  task_name: string;
  delay_seconds: number;
  executable: string;
  working_dir: string;
  arguments: string;
  registered_executable?: string;
  registered_working_dir?: string;
  matches_current: boolean;
  ollama_running: boolean;
}

export interface Integrations {
  email: { configured: boolean; has_password: boolean };
  mcp: { name: string; state: 'connecting' | 'signin' | 'ready' | 'error'; error: string; tools: number; target: string }[];
  tool_count: number;
  tools?: ToolInfo[];
  wake: { state: 'off' | 'starting' | 'listening' | 'error'; error: string; device: string; wakes: number; silent: boolean;
    speech: 'off' | 'loading' | 'ready' | 'unavailable'; utterances: number; near_misses: string[]; voiceprint?: number };
  voice_session?: { state: string; error: string; ptt_active: boolean; speaking: boolean; input_device: string; output_device: string; tts_rate: number; barge_in: boolean; browser_tts_fallback: boolean; active_run_id: string | null };
  audio_devices?: { inputs: AudioDevice[]; outputs: AudioDevice[] };
  voices: { name: string; gender: string; language: string }[];
  default_voice: string;
  vault: string[];
  speech?: { stt: SpeechEngine[]; tts: SpeechEngine[] };
  startup?: StartupStatus;
}

export interface ProviderStatus {
  id: string;
  label: string;
  local: boolean;
  needs_key: boolean;
  has_key: boolean;
  key_help: string;
  state: 'ok' | 'no_key' | 'unreachable' | 'error' | 'no_model' | 'blocked' | 'testing' | 'unknown';
  detail: string;
  latency_ms: number | null;
  models: string[];
  model: string | null; // used for demanding requests
  fast_model: string | null; // used for short, simple requests
  auto: boolean; // chosen by Jarvis from live tests
  alternates: string[]; // fallback models, best first
  bench: ModelBench[];
  bench_at: number | null;
}

export interface ModelBench {
  model: string;
  ok: boolean;
  tool_ok: boolean;
  latency_ms: number;
  error: string;
}

export interface HistoryItem {
  role: 'user' | 'assistant';
  text: string;
  provider: string | null;
  model: string | null;
  ts: string | null;
}

export interface Telemetry {
  cpu_percent: number;
  ram_percent: number;
  ram_used_gb: number;
  ram_total_gb: number;
  gpu: { name: string; percent: number; vram_used_gb: number; vram_total_gb: number; temp_c: number | null } | null;
  disks: { mount: string; free_gb: number; total_gb: number; percent: number }[];
  net_down_kbps: number;
  net_up_kbps: number;
  battery: { percent: number; plugged: boolean } | null;
  top: { name: string; mem_mb: number; cpu_percent: number; count: number }[];
  wake?: { level: number; score: number } | null; // microphone level and recent best match while listening
}

export interface ApprovalRequest {
  approval_id: string;
  run_id: string;
  call_id: string;
  tool: string;
  summary: string;
  args: Record<string, unknown>;
  tier: Tier;
  reason: string;
  can_remember: boolean;
  timeout_s: number;
}

export interface AuditItem {
  id: number;
  ts: string;
  run_id: string;
  tool: string;
  args: Record<string, unknown>;
  tier: Tier;
  decision: string;
  decided_by: string;
  status: string;
  duration_ms: number;
  error: string | null;
}

export type ToolStatus = 'ok' | 'error' | 'denied' | 'refused' | 'cancelled';

// ---- core → HUD -------------------------------------------------------------------------------
export interface RunSummary {
  id: string; name: string; goal: string; status: string; progress: number; error: string | null;
}

export interface RunDetail extends RunSummary {
  steps: { id: number; description: string; status: string }[];
  result: unknown;
}
export interface SavedWorkflow {
  id: string; name: string; version: number;
  inputs: { left: string; right: string; keys: string[]; left_sheet: string | null; right_sheet: string | null; metric?: string | null; export_workbook?: boolean };
}
export interface RunPage {
  tasks: RunSummary[]; saved: SavedWorkflow[];
  schedules: { id: string; name: string; schedule: string; status: string; next_run_at: string | null }[];
  detail: RunDetail | null;
  result: Record<string, unknown> | null; error: string | null;
}

export type ResourceProfile = 'idle' | 'interactive' | 'intensive' | 'low_resource' | 'battery';

export interface ResourceGpuInfo {
  index: number;
  name: string;
  vendor: string;
  total_vram_mb: number;
  used_vram_mb: number;
  free_vram_mb: number;
  utilization_percent: number;
  temp_c: number | null;
  power_w: number | null;
  driver_version: string;
  compute_cap: string;
  pstate: string;
  is_discrete: boolean;
}

export interface LocalModelInfo {
  name: string;
  provider: string;
  size_gb: number;
  params: string;
  quant: string;
  context_length: number;
  capabilities: string[];
  estimated_vram_mb: number;
  estimated_ram_spill_mb: number;
  fits_vram: boolean;
  loaded: boolean;
  active_vram_mb: number;
  is_cloud_proxy: boolean;
}

export interface BenchmarkRecord {
  target: string;
  backend: string;
  ok: boolean;
  cold_ms: number | null;
  warm_ms: number | null;
  load_ms: number | null;
  tok_per_s: number | null;
  vram_mb: number | null;
  tool_ok: boolean | null;
  error: string;
  created_at: string;
}

export interface ResourcesSnapshot {
  hardware: {
    timestamp: string;
    os_name: string;
    os_version: string;
    cpu: {
      model: string;
      architecture: string;
      physical_cores: number;
      logical_threads: number;
      utilization_percent: number;
      max_clock_mhz: number;
      current_clock_mhz: number;
    };
    memory: {
      total_gb: number;
      available_gb: number;
      used_gb: number;
      percent: number;
      swap_total_gb: number;
      swap_used_gb: number;
      swap_percent: number;
    };
    gpus: ResourceGpuInfo[];
    primary_gpu: ResourceGpuInfo | null;
    disks: { mount: string; free_gb: number; total_gb: number; percent: number; bus_type: string; media_type: string; read_mb_s: number | null; write_mb_s: number | null }[];
    battery: { present: boolean; plugged: boolean; percent: number } | null;
    net_down_kbps: number;
    net_up_kbps: number;
    acceleration_apis: string[];
    top_processes: { name: string; mem_mb: number; cpu_percent: number; count: number }[];
  };
  software: {
    scanned_at: string;
    ollama_running: boolean;
    ollama_version: string;
    ollama_cuda_dirs: string[];
    lmstudio_running: boolean;
    omnivoice_python: string;
    omnivoice_cuda: boolean;
    winrt_ocr_langs: string[];
    ffmpeg_path: string;
    hf_cache_dir: string;
    whisper_cache_dir: string;
    dev_tools: Record<string, string>;
    local_models: LocalModelInfo[];
  };
  profile: {
    profile: ResourceProfile;
    reason: string;
    max_agents: number;
    max_bg_tasks: number;
    allow_embeddings: boolean;
    allow_omnivoice: boolean;
    prefer_cuda_stt: boolean;
    stt_model: string;
    default_num_ctx: number;
    ollama_keep_alive: string | number;
    telemetry_interval_s: number;
  };
  manual_profile: ResourceProfile | null;
  gpu_owner: string;
  workload_slots: Record<string, number>;
  active_agents: { id: string; name?: string; goal: string; status: string; progress: number }[];
  bg_tasks: { id: string; name: string; status: string; progress: number }[];
  active_model: Record<string, unknown> | null;
  benchmarks: BenchmarkRecord[];
  decisions: Record<string, unknown>[];
}

export type ServerMessage =
  | ({ type: 'runs.page'; poll: boolean } & RunPage)
  | ({ type: 'resources' } & ResourcesSnapshot)
  | {
      type: 'ready';
      v: number;
      version: string;
      state: AgentState;
      settings: Settings;
      providers: ProviderStatus[];
      history: HistoryItem[];
      approvals: ApprovalRequest[];
      hotkeys: { summon: string; kill: string };
      busy: boolean;
      has_window: boolean;
      can_background?: boolean;
      integrations: Integrations;
    }
  | { type: 'state'; state: AgentState; detail: string }
  | ({ type: 'telemetry' } & Telemetry)
  | { type: 'providers'; providers: ProviderStatus[] }
  | { type: 'history'; messages: HistoryItem[] }
  | { type: 'user.echo'; text: string; run_id: string }
  | { type: 'assistant.start'; run_id: string; provider: string; provider_label: string; model: string }
  | { type: 'assistant.delta'; run_id: string; text: string }
  | { type: 'assistant.done'; run_id: string; cancelled: boolean; has_tools?: boolean; input_tokens?: number; output_tokens?: number }
  | { type: 'tool.start'; run_id: string; call_id: string; tool: string; tier: Tier; summary: string; args: Record<string, unknown> }
  | { type: 'tool.end'; call_id: string; status: ToolStatus; duration_ms: number; error: string | null }
  | ({ type: 'approval.request' } & ApprovalRequest)
  | { type: 'approval.resolved'; approval_id: string; decision: 'allow' | 'deny' | 'timeout' }
  | { type: 'settings'; settings: Settings }
  | { type: 'audit.page'; items: AuditItem[]; has_more: boolean; append: boolean }
  | { type: 'ui.focus'; reason?: 'hotkey' | 'wake'; text?: string } // text: command spoken after the wake word
  | ({ type: 'integrations' } & Integrations)
  | { type: 'selfheal'; faults: Fault[]; repairs: Recovery[] }
  | { type: 'wake.calibration'; state: 'listening' | 'done' | 'unavailable'; items: CalibrationItem[] }
  | ({ type: 'voice.training' } & VoiceTraining)
  | { type: 'voice.session'; state: 'idle' | 'wake' | 'listening' | 'processing' | 'speaking' | 'final' | 'ended' | 'error'; text: string; window_s?: number; ptt?: boolean; error?: string; detail?: string; submitted?: boolean; input_device?: string; output_device?: string }
  | { type: 'voice.level'; level: number }
  | { type: 'notice'; level: 'info' | 'warn'; message: string }
  | { type: 'error'; message: string; code: string; run_id?: string }
  | { type: 'memory.update'; id: string; op: string; [k: string]: unknown }
  | { type: 'schedule.fire'; name: string; [k: string]: unknown }
  | { type: 'agent.update'; agent_id: string; status: string; [k: string]: unknown }
  | { type: 'clipboard.new'; id: number; text: string; app: string }
  | { type: 'screen.capture'; text: string; app: string }
  | { type: 'telegram.message'; chat_id: string; text: string }
  | { type: 'ha.state'; entity_id: string; state: string; [k: string]: unknown }
  | { type: 'bg_task.update'; task_id: string; status: string; progress: number; name: string }
  | { type: 'bg_task.step'; [k: string]: unknown }
  | { type: 'research.progress'; [k: string]: unknown }
  | { type: 'research.done'; [k: string]: unknown }
  | { type: 'routine.fire'; [k: string]: unknown }
  | { type: 'routine.result'; [k: string]: unknown }
  | { type: 'undo.pushed'; [k: string]: unknown }
  | { type: 'verify.result'; [k: string]: unknown }
  | { type: 'ladder.stats'; [k: string]: unknown };

// ---- HUD → core -------------------------------------------------------------------------------
export type ClientMessage =
  | { type: 'runs.action'; action: 'list' | 'detail' | 'cancel' | 'reconcile' | 'save' | 'run' | 'schedule' | 'test'
      | 'health' | 'pause_schedule' | 'resume_schedule' | 'handover' | 'revise';
      id?: string; name?: string; schedule?: string; inputs?: Record<string, unknown>; poll?: boolean }
  | { type: 'hello'; token: string; v: number }
  | { type: 'user.message'; text: string }
  | { type: 'run.cancel' }
  | { type: 'approval.respond'; approval_id: string; decision: 'allow' | 'deny'; remember: boolean }
  | { type: 'conversation.new' }
  | { type: 'settings.set'; patch: Partial<Settings> | Record<string, unknown> }
  | { type: 'secret.set'; provider: string; value: string }
  | { type: 'providers.refresh'; retest?: boolean }
  | { type: 'audit.query'; before_id?: number | null; tool?: string | null; min_tier?: number | null; limit?: number }
  | { type: 'window.control'; action: 'minimize' | 'toggle_maximize' | 'close' }
  | { type: 'wake.calibrate' }
  | { type: 'voice.train'; action: 'start' | 'skip' | 'cancel' }
  | { type: 'voice.preview'; voice: string }
  | { type: 'voice.ptt'; action: 'start' | 'stop' | 'toggle' }
  | { type: 'voice.stop_speaking' }
  | { type: 'selfheal.action'; action: 'list' | 'propose' | 'apply' | 'rollback' | 'dismiss'; fault_id?: string }
  | { type: 'client.error'; message: string; stack?: string }
  | { type: 'resources.action'; action: 'refresh' | 'set_profile' | 'run_benchmarks' | 'unload_model'; profile?: ResourceProfile | 'auto'; model?: string }
  | { type: 'startup.action'; action: 'enable' | 'disable' | 'start_now' | 'refresh' };

export interface SpeechEngine { id: string; label: string; note: string; model: string; voice: string; ready: boolean; selectable: boolean }
export interface Fault {
  id: string; source: 'core' | 'display'; kind: string; message: string; traceback: string; file: string; line: number;
  count: number; first: string; last: string; diagnosis: string; diff: string; check: string; note: string;
  status: 'open' | 'diagnosing' | 'checking' | 'proposed' | 'applied' | 'rolled_back' | 'dismissed';
}
export interface Recovery { at: string; what: string; detail: string; ok: boolean }

export const PROTOCOL_VERSION = 1;
