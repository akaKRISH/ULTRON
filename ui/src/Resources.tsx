import { useEffect, useState } from 'react';
import { Activity, Battery, Cpu, Database, Gauge, HardDrive, Play, RefreshCw, Server, Trash2 } from 'lucide-react';
import type { ResourceProfile } from './protocol';
import { send } from './socket';
import { useHud } from './store';

const PROFILES: { id: ResourceProfile | 'auto'; label: string; desc: string }[] = [
  { id: 'auto', label: 'Auto', desc: 'Adaptive hysteresis based on voice, GPU load & battery' },
  { id: 'idle', label: 'Idle', desc: 'Balanced local models, background indexing allowed' },
  { id: 'interactive', label: 'Interactive', desc: 'Voice active — defers heavy background jobs' },
  { id: 'intensive', label: 'Intensive', desc: 'Maximizes throughput for active runs' },
  { id: 'low_resource', label: 'Low Resource', desc: 'Conserves RAM/VRAM under memory pressure' },
  { id: 'battery', label: 'Battery', desc: 'Limits GPU/CPU heavy tasks on battery power' },
];

function Meter({ label, value, max, unit, detail }: { label: string; value: number; max: number; unit: string; detail?: string }) {
  const pct = max > 0 ? Math.min(100, Math.max(0, (value / max) * 100)) : 0;
  const tone = pct >= 90 ? 'bad' : pct >= 75 ? 'warn' : 'ok';
  return (
    <div className="res-meter">
      <div className="res-meter__head">
        <span>{label}</span>
        <strong className="mono">{value.toFixed(1)} / {max.toFixed(1)} {unit} ({pct.toFixed(0)}%)</strong>
      </div>
      <div className="res-bar" role="progressbar" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100} aria-label={label}>
        <i className={`res-bar__fill res-bar__fill--${tone}`} style={{ width: `${pct}%` }} />
      </div>
      {detail && <p className="muted res-meter__detail">{detail}</p>}
    </div>
  );
}

export function ResourcesView() {
  const res = useHud((s) => s.resources);
  const online = useHud((s) => s.conn === 'online');
  const [benching, setBenching] = useState(false);

  useEffect(() => {
    if (online) send({ type: 'resources.action', action: 'refresh' });
  }, [online]);

  useEffect(() => {
    setBenching(false);
  }, [res?.benchmarks]);

  const hw = res?.hardware;
  const sw = res?.software;
  const prof = res?.profile;
  const gpu = hw?.primary_gpu ?? null;
  const selectedProfile = res?.manual_profile ?? 'auto';

  return (
    <div className="view resources">
      <header className="view__head res-head">
        <div>
          <h1>Resources</h1>
          <p className="muted">Live hardware telemetry, adaptive execution profile, local VRAM admission, and measured benchmarks.</p>
        </div>
        <div className="res-actions">
          <button
            className="btn btn--ghost"
            disabled={!online}
            onClick={() => send({ type: 'resources.action', action: 'refresh' })}
          >
            <RefreshCw size={14} aria-hidden="true" /> Refresh
          </button>
          <button
            className="btn"
            disabled={!online || benching}
            onClick={() => {
              setBenching(true);
              send({ type: 'resources.action', action: 'run_benchmarks' });
            }}
          >
            <Play size={14} aria-hidden="true" /> {benching ? 'Benchmarking…' : 'Run Benchmarks'}
          </button>
        </div>
      </header>

      {!res ? (
        <div className="empty">
          <p>{online ? 'Scanning local hardware and runtimes…' : 'Core is offline. Connect to inspect hardware resources.'}</p>
        </div>
      ) : (
        <>
          <section className="res-grid" aria-label="Hardware gauges">
            <article className="card res-card">
              <div className="card__head">
                <h2><Gauge size={14} aria-hidden="true" /> GPU &amp; VRAM</h2>
                {gpu ? (
                  <span className="chip-s chip-s--ok">{gpu.name}</span>
                ) : (
                  <span className="chip-s chip-s--quiet">No discrete GPU</span>
                )}
              </div>
              {gpu ? (
                <>
                  <Meter
                    label="VRAM Allocation"
                    value={gpu.used_vram_mb / 1024}
                    max={gpu.total_vram_mb / 1024}
                    unit="GB"
                    detail={`Free: ${(gpu.free_vram_mb / 1024).toFixed(2)} GB · Util: ${gpu.utilization_percent.toFixed(0)}%${gpu.temp_c != null ? ` · ${gpu.temp_c}°C` : ''}${gpu.power_w != null ? ` · ${gpu.power_w.toFixed(0)}W` : ''}`}
                  />
                  <p className="muted mono res-meta">
                    Owner: {res.gpu_owner || 'none'} · Driver {gpu.driver_version || 'n/a'} · CC {gpu.compute_cap || 'n/a'}
                  </p>
                </>
              ) : (
                <p className="muted">Running CPU inference fallback.</p>
              )}
            </article>

            <article className="card res-card">
              <div className="card__head">
                <h2><Cpu size={14} aria-hidden="true" /> CPU &amp; System RAM</h2>
                <span className="chip-s chip-s--quiet">{hw?.cpu.physical_cores ?? 0}C / {hw?.cpu.logical_threads ?? 0}T</span>
              </div>
              {hw && (
                <>
                  <Meter
                    label="System Memory"
                    value={hw.memory.used_gb}
                    max={hw.memory.total_gb}
                    unit="GB"
                    detail={`Available: ${hw.memory.available_gb.toFixed(1)} GB · Swap: ${hw.memory.swap_used_gb.toFixed(1)}/${hw.memory.swap_total_gb.toFixed(1)} GB`}
                  />
                  <Meter
                    label="CPU Utilization"
                    value={hw.cpu.utilization_percent}
                    max={100}
                    unit="%"
                    detail={`${hw.cpu.model}${hw.cpu.current_clock_mhz ? ` · ${(hw.cpu.current_clock_mhz / 1000).toFixed(2)} GHz` : ''}`}
                  />
                </>
              )}
            </article>

            <article className="card res-card">
              <div className="card__head">
                <h2><Activity size={14} aria-hidden="true" /> Execution Profile</h2>
                {prof && (
                  <span className={`chip-s chip-s--${prof.profile === 'low_resource' ? 'bad' : prof.profile === 'interactive' ? 'wake' : 'ok'}`}>
                    {prof.profile}
                  </span>
                )}
              </div>
              {prof && (
                <>
                  <p className="muted">{prof.reason || 'Adaptive scheduler active'}</p>
                  <div className="res-pills">
                    <span className="tag">STT: {prof.prefer_cuda_stt ? 'CUDA' : 'CPU'} ({prof.stt_model})</span>
                    <span className="tag">ctx: {prof.default_num_ctx}</span>
                    <span className="tag">keep_alive: {String(prof.ollama_keep_alive)}</span>
                    <span className="tag">agents ≤ {prof.max_agents}</span>
                    <span className="tag">bg ≤ {prof.max_bg_tasks}</span>
                    <span className="tag">embeddings: {prof.allow_embeddings ? 'on' : 'deferred'}</span>
                    <span className="tag">omnivoice: {prof.allow_omnivoice ? 'on' : 'deferred'}</span>
                  </div>
                </>
              )}
              <div className="field res-profile-select">
                <label htmlFor="res-profile">Profile Override</label>
                <select
                  id="res-profile"
                  disabled={!online}
                  value={selectedProfile}
                  onChange={(e) => send({ type: 'resources.action', action: 'set_profile', profile: e.target.value as ResourceProfile | 'auto' })}
                >
                  {PROFILES.map((p) => (
                    <option key={p.id} value={p.id}>{p.label} — {p.desc}</option>
                  ))}
                </select>
              </div>
            </article>

            <article className="card res-card">
              <div className="card__head">
                <h2><Battery size={14} aria-hidden="true" /> Power, Storage &amp; Slots</h2>
                {hw?.battery ? (
                  <span className={`chip-s chip-s--${hw.battery.plugged ? 'ok' : hw.battery.percent < 25 ? 'bad' : 'quiet'}`}>
                    {hw.battery.percent.toFixed(0)}% {hw.battery.plugged ? 'AC' : 'Battery'}
                  </span>
                ) : (
                  <span className="chip-s chip-s--ok">AC Power</span>
                )}
              </div>
              <div className="res-slots">
                {Object.entries(res.workload_slots).map(([kind, count]) => (
                  <span key={kind} className="tag mono">{kind}: {count}</span>
                ))}
                {Object.keys(res.workload_slots).length === 0 && <span className="muted">No active workload slots</span>}
              </div>
              <ul className="res-disks">
                {hw?.disks.map((d) => (
                  <li key={d.mount} className="mono">
                    <HardDrive size={12} aria-hidden="true" /> <strong>{d.mount}</strong> {d.free_gb.toFixed(1)} GB free / {d.total_gb.toFixed(0)} GB ({d.percent}%)
                  </li>
                ))}
              </ul>
              {hw?.acceleration_apis && hw.acceleration_apis.length > 0 && (
                <p className="muted mono res-meta">APIs: {hw.acceleration_apis.join(', ')}</p>
              )}
            </article>
          </section>

          <section className="card">
            <div className="card__head">
              <h2><Database size={14} aria-hidden="true" /> Local Models &amp; VRAM Admission</h2>
              <span className="muted mono">
                Ollama {sw?.ollama_running ? (sw.ollama_version || 'online') : 'offline'} · OmniVoice {sw?.omnivoice_python ? (sw.omnivoice_cuda ? 'CUDA ready' : 'CPU') : 'not found'} · WinRT OCR {sw?.winrt_ocr_langs.length ? sw.winrt_ocr_langs.join(', ') : 'unavailable'}
              </span>
            </div>
            {!sw?.local_models.length ? (
              <p className="muted">No local models discovered.</p>
            ) : (
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th scope="col">Model</th>
                      <th scope="col">Provider</th>
                      <th scope="col">Size</th>
                      <th scope="col">Est. VRAM</th>
                      <th scope="col">VRAM Fit</th>
                      <th scope="col">State</th>
                      <th scope="col">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sw.local_models.map((m) => (
                      <tr key={`${m.provider}:${m.name}`}>
                        <td className="mono">
                          <strong>{m.name}</strong>
                          {m.capabilities.length > 0 && <div className="muted">{m.capabilities.join(', ')}</div>}
                        </td>
                        <td>{m.provider}</td>
                        <td className="mono">{m.size_gb.toFixed(2)} GB {m.quant && `(${m.quant})`}</td>
                        <td className="mono">
                          {(m.estimated_vram_mb / 1024).toFixed(2)} GB
                          {m.estimated_ram_spill_mb > 0 && <div className="muted">+{(m.estimated_ram_spill_mb / 1024).toFixed(1)} GB spill</div>}
                        </td>
                        <td>
                          {m.is_cloud_proxy ? (
                            <span className="tag">Cloud proxy</span>
                          ) : m.fits_vram ? (
                            <span className="tag tier--0">Fits VRAM</span>
                          ) : (
                            <span className="tag tier--2">Spills RAM</span>
                          )}
                        </td>
                        <td>
                          {m.loaded ? (
                            <span className="chip-s chip-s--ok">Loaded ({(m.active_vram_mb / 1024).toFixed(2)} GB)</span>
                          ) : (
                            <span className="muted">Idle</span>
                          )}
                        </td>
                        <td>
                          {m.loaded && m.provider === 'ollama' && (
                            <button
                              className="btn btn--ghost"
                              disabled={!online}
                              onClick={() => send({ type: 'resources.action', action: 'unload_model', model: m.name })}
                              title={`Unload ${m.name} from VRAM`}
                            >
                              <Trash2 size={12} aria-hidden="true" /> Unload
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="card">
            <div className="card__head">
              <h2><Server size={14} aria-hidden="true" /> Measured Benchmarks</h2>
              <span className="muted">Recorded in SQLite for model routing</span>
            </div>
            {!res.benchmarks.length ? (
              <p className="muted">No benchmarks recorded yet. Click Run Benchmarks to measure Ollama LLM, bge-m3 embeddings, and Whisper STT.</p>
            ) : (
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th scope="col">Target</th>
                      <th scope="col">Backend</th>
                      <th scope="col">Status</th>
                      <th scope="col">Cold / Warm</th>
                      <th scope="col">Throughput</th>
                      <th scope="col">VRAM</th>
                    </tr>
                  </thead>
                  <tbody>
                    {res.benchmarks.map((b) => (
                      <tr key={`${b.target}:${b.backend}`}>
                        <td className="mono">{b.target}</td>
                        <td className="mono">{b.backend}</td>
                        <td>{b.ok ? <span className="tag tier--0">OK</span> : <span className="tag tier--3" title={b.error}>FAIL</span>}</td>
                        <td className="mono">
                          {b.cold_ms != null ? `${b.cold_ms.toFixed(0)} ms` : '—'} / {b.warm_ms != null ? `${b.warm_ms.toFixed(0)} ms` : '—'}
                        </td>
                        <td className="mono">{b.tok_per_s != null ? `${b.tok_per_s.toFixed(1)} tok/s` : '—'}</td>
                        <td className="mono">{b.vram_mb != null ? `${b.vram_mb.toFixed(0)} MB` : '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
