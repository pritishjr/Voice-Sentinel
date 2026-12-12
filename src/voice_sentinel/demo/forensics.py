"""Printable HTML Forensic Audit Report renderer (zero heavy PDF system deps)."""

from __future__ import annotations

import html

from voice_sentinel.contracts import AuthDecision, DecisionEnum

BADGE_COLORS = {
    DecisionEnum.ALLOW: ("#0f5132", "#d1e7dd", "#198754"),
    DecisionEnum.DENY: ("#842029", "#f8d7da", "#dc3545"),
    DecisionEnum.STEP_UP_LIVENESS: ("#664d03", "#fff3cd", "#f59e0b"),
    DecisionEnum.INDETERMINATE_RETRY: ("#383d41", "#e2e3e5", "#6c757d"),
}


def render_forensic_report_html(decision: AuthDecision) -> str:
    fg, bg, border = BADGE_COLORS.get(decision.decision, ("#111", "#eee", "#999"))
    s = decision.scores
    rc = s.replay_cues
    ch = decision.channel
    win = decision.window
    ex = decision.explainability

    reason_pills = "".join(
        f'<span class="pill">{html.escape(code)}</span>' for code in ex.reason_codes
    )
    model_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td><code>{html.escape(v)}</code></td></tr>"
        for k, v in ex.model_versions.items()
    )
    anomaly_rows = (
        "".join(
            f"<tr><td>{w.start_ms} ms – {w.end_ms} ms</td><td><code>{html.escape(w.signal)}</code></td></tr>"
            for w in ex.anomaly_windows_ms
        )
        or "<tr><td colspan='2'>No suspicious time segments flagged.</td></tr>"
    )
    spec_html = (
        f'<img src="{decision.spectrogram_b64}" alt="Mel Spectrogram" class="spec" />'
        if decision.spectrogram_b64
        else "<p>No spectrogram captured.</p>"
    )
    asv_str = (
        f"{s.asv_llr:+.3f} (cosine {s.asv_cosine:.4f})"
        if s.asv_llr is not None and s.asv_cosine is not None
        else "N/A (CM-Only mode or speaker not enrolled)"
    )
    pur_str = (
        f"{s.purification_delta:.3f} (ran dual-view jitter + companding)"
        if s.purification_ran and s.purification_delta is not None
        else "Skipped (clear passive margin)"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Voice Sentinel Forensic Report — {html.escape(decision.decision_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px auto; max-width: 900px; color: #1f2328; background: #ffffff; line-height: 1.5; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #d0d7de; padding-bottom: 14px; margin-bottom: 20px; }}
  .badge {{ display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 14px; color: {fg}; background: {bg}; border: 1px solid {border}; }}
  .btn {{ padding: 8px 14px; background: #0969da; color: #fff; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 18px; }}
  .card {{ border: 1px solid #d0d7de; border-radius: 8px; padding: 14px 16px; background: #f6f8fa; }}
  .card h3 {{ margin: 0 0 10px 0; font-size: 14px; text-transform: uppercase; letter-spacing: 0.04em; color: #57606a; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; background: #fff; }}
  th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid #e5e7eb; }}
  th {{ background: #f3f4f6; color: #374151; }}
  .pill {{ display: inline-block; background: #eef2ff; color: #1e3a8a; border: 1px solid #c7d2fe; padding: 3px 9px; border-radius: 6px; font-size: 12px; font-family: monospace; margin: 2px 4px 2px 0; }}
  .spec {{ width: 100%; border-radius: 6px; border: 1px solid #30363d; }}
  .summary {{ padding: 12px 16px; border-left: 4px solid {border}; background: #f8fafc; margin-bottom: 18px; font-size: 14px; }}
  @media print {{ .no-print {{ display: none; }} body {{ margin: 0; }} }}
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <h1 style="margin:0;font-size:22px;">Voice Sentinel — Biometric Forensic Report</h1>
      <div style="font-size:12px;color:#57606a;margin-top:4px;">
        Decision ID: <code>{html.escape(decision.decision_id)}</code> · Session: <code>{html.escape(decision.session_id)}</code> · UTC: {html.escape(decision.timestamp_utc)}
      </div>
    </div>
    <div>
      <span class="badge">{html.escape(decision.decision.value)} ({decision.confidence * 100:.1f}%)</span>
      <button class="btn no-print" onclick="window.print()" style="margin-left:10px;">Print / Save PDF</button>
    </div>
  </div>

  <div class="summary">
    <strong>Executive Assessment:</strong> {html.escape(ex.summary)}
    <div style="margin-top:8px;">{reason_pills}</div>
  </div>

  <div class="grid">
    <div class="card">
      <h3>Calibrated Score Breakdown (LLR)</h3>
      <table>
        <tr><th>Component</th><th>Score</th></tr>
        <tr><td>Composite Spoof LLR</td><td><strong>{s.spoof_llr:+.3f}</strong></td></tr>
        <tr><td>CM1 (XLS-R 300M)</td><td>{s.cm1_xlsr_llr:+.3f} (p_bona={s.cm1_bonafide_prob:.3f})</td></tr>
        <tr><td>CM2 (Wav2Vec2-Base)</td><td>{s.cm2_secondary_llr:+.3f} (p_bona={s.cm2_bonafide_prob:.3f})</td></tr>
        <tr><td>Physical Replay DSP LLR</td><td>{s.replay_llr:+.3f}</td></tr>
        <tr><td>ASV Speaker Match</td><td>{html.escape(asv_str)}</td></tr>
        <tr><td>SSL OOD Cosine Distance</td><td>{s.ood_distance:.4f}</td></tr>
        <tr><td>Adversarial Purification Delta</td><td>{html.escape(pur_str)}</td></tr>
      </table>
    </div>
    <div class="card">
      <h3>Channel, Latency & Replay DSP Cues</h3>
      <table>
        <tr><th>Metric</th><th>Observed Value</th></tr>
        <tr><td>Auth Mode / Speaker</td><td>{html.escape(decision.mode.value)} / {html.escape(decision.speaker_id or "unenrolled")}</td></tr>
        <tr><td>Channel Class / Codec</td><td><strong>{html.escape(ch.channel_class.value)}</strong> ({html.escape(ch.codec)})</td></tr>
        <tr><td>Effective Bandwidth (f99) / SNR</td><td>{ch.effective_bandwidth_hz:.0f} Hz / {ch.snr_db:.1f} dB</td></tr>
        <tr><td>Voiced Window / Latency</td><td>{win.voiced_duration_ms} ms / <strong>{win.processing_latency_ms:.1f} ms</strong></td></tr>
        <tr><td>Cabinet Spectral Tilt</td><td>{rc.spectral_tilt_db:+.2f} dB</td></tr>
        <tr><td>Sub-Bass Proximity Ratio</td><td>{rc.sub_bass_ratio_db:+.2f} dB</td></tr>
        <tr><td>Comb Reflection / THD Delta</td><td>{rc.comb_reflection_ratio:.2f}x / {rc.thd_peak_delta:+.4f}</td></tr>
      </table>
    </div>
  </div>

  <div class="card" style="margin-bottom:18px;">
    <h3>STFT Log-Power Spectrogram & Highlighted Anomaly Windows</h3>
    {spec_html}
    <table style="margin-top:10px;">
      <tr><th>Time Window</th><th>Flagged Signal</th></tr>
      {anomaly_rows}
    </table>
  </div>

  <div class="card">
    <h3>Frozen Model Provenance (Zero-Training Stack)</h3>
    <table>
      <tr><th>Component</th><th>Checkpoint / Version</th></tr>
      {model_rows}
    </table>
  </div>
</body>
</html>
"""
