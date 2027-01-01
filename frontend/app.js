(() => {
  "use strict";

  const STORAGE_KEY = "cv_builder_active_session_id";
  let state = {
    mode: "A",
    sessionId: localStorage.getItem(STORAGE_KEY) || null,
    summary: null,
    busy: false,
  };

  const $ = (id) => document.getElementById(id);

  function showError(msg) {
    const el = $("error-banner");
    el.textContent = msg;
    el.classList.remove("hidden");
  }
  function clearMessages() {
    $("error-banner").classList.add("hidden");
    $("status-banner").classList.add("hidden");
  }
  function showStatus(msg) {
    const el = $("status-banner");
    el.textContent = msg;
    el.classList.remove("hidden");
  }
  function setBusy(isBusy, label) {
    state.busy = isBusy;
    if (isBusy && label) showStatus(label);
    document.querySelectorAll("button[type='submit'], #btn-deny, #btn-skip, #btn-finish-chat, #btn-confirm-profile, #btn-generate-cv").forEach((btn) => {
      if (btn.id === "btn-generate-cv") {
        const confirmed = Boolean(state.summary && state.summary.confirmed_revision === state.summary.revision);
        btn.disabled = isBusy || !confirmed;
        return;
      }
      btn.disabled = isBusy;
    });
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, { credentials: "same-origin", ...options });
    if (res.status === 204) return null;
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.message || `Request failed (${res.status})`);
    }
    return data;
  }

  function setMode(mode) {
    state.mode = mode;
    $("pick-path-a").classList.toggle("active", mode === "A");
    $("pick-path-a").setAttribute("aria-pressed", String(mode === "A"));
    $("pick-path-b").classList.toggle("active", mode === "B");
    $("pick-path-b").setAttribute("aria-pressed", String(mode === "B"));
    $("cv-upload-wrap").classList.toggle("hidden", mode !== "B");
  }

  function renderActivity(summary) {
    const list = $("activity-list");
    list.replaceChildren();
    $("session-status-pill").textContent = summary ? summary.status : "Idle";
    if (!summary) {
      $("verdicts-section").classList.add("hidden");
      $("verdicts-list").replaceChildren();
      return;
    }

    (summary.activity_log || []).forEach((item) => {
      const row = document.createElement("div");
      row.className = "activity-row";
      const title = document.createElement("strong");
      title.textContent = `${item.agent_name} (${item.status})`;
      const desc = document.createElement("div");
      desc.textContent = item.decision_summary;
      row.append(title, desc);
      list.appendChild(row);
    });
  }

  async function loadVerdicts(sessionId) {
    try {
      const act = await apiFetch(`/api/v1/sessions/${sessionId}/activity`);
      const vList = $("verdicts-list");
      vList.replaceChildren();
      const history = act.fact_check_history || [];
      if (!history.length) {
        $("verdicts-section").classList.add("hidden");
        return;
      }
      $("verdicts-section").classList.remove("hidden");
      history.forEach((rep) => {
        (rep.verdicts || []).forEach((v) => {
          const row = document.createElement("div");
          const ok = v.verdict === "SUPPORTED";
          row.className = `verdict-row ${ok ? "supported" : "rejected"}`;
          const hdr = document.createElement("strong");
          hdr.textContent = `[Attempt ${rep.attempt}] ${v.claim_id}: ${v.verdict}`;
          const msg = document.createElement("div");
          msg.textContent = `${v.claim_text} — ${v.reason}`;
          row.append(hdr, msg);
          vList.appendChild(row);
        });
      });
    } catch (_) {
      // Non-fatal UI panel fetch
    }
  }

  function renderGapAnalysis(summary) {
    if (!summary.gap_report) {
      $("screen-gaps").classList.add("hidden");
      return;
    }
    $("screen-gaps").classList.remove("hidden");
    const baseScore = summary.baseline_ats ? summary.baseline_ats.total_score : null;
    $("baseline-ats-pill").textContent = baseScore !== null ? `ATS Before: ${baseScore}/100` : "ATS Before: N/A";

    const warnEl = $("gap-warnings");
    const warns = summary.gap_report.reading_order_warnings || [];
    if (warns.length) {
      warnEl.textContent = warns.join(" | ");
      warnEl.classList.remove("hidden");
    } else {
      warnEl.classList.add("hidden");
    }

    const grid = $("gap-list");
    grid.replaceChildren();
    const icons = {
      direct_match: "✓ Matched",
      transferable_only: "~ Transferable",
      missing_plausible: "? Missing (Ask)",
      missing_no_signal: "— Missing",
    };
    (summary.gap_report.entries || []).forEach((g) => {
      const row = document.createElement("div");
      row.className = "gap-row";
      const head = document.createElement("strong");
      head.textContent = `${icons[g.classification] || g.classification}: ${g.requirement_text} `;
      const note = document.createElement("div");
      note.className = "muted small";
      note.textContent = g.rationale;
      row.append(head, note);
      grid.appendChild(row);
    });
  }

  function renderProfileReview(summary) {
    $("revision-badge").textContent = `Revision ${summary.revision}`;
    const prof = summary.candidate_profile || {};
    $("input-full-name").value = prof.full_name || "";
    $("input-contact-line").value = prof.contact_line || "";

    const conflicts = (prof.conflicts || []).filter((c) => !c.resolved);
    const confBox = $("conflict-alert");
    if (conflicts.length) {
      confBox.replaceChildren();
      conflicts.forEach((c) => {
        const line = document.createElement("div");
        line.textContent = `Conflict on ${c.field_name}: CV says "${c.existing_value}" vs Chat says "${c.incoming_value}". `;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-secondary";
        btn.textContent = "Keep Original Source";
        btn.onclick = () => applyProfilePatch([{ op: "resolve_conflict", conflict_id: c.conflict_id, value: "Kept verified source" }]);
        line.appendChild(btn);
        confBox.appendChild(line);
      });
      confBox.classList.remove("hidden");
    } else {
      confBox.classList.add("hidden");
    }

    const list = $("facts-list");
    list.replaceChildren();
    (prof.facts || []).filter((f) => f.status !== "superseded").forEach((f) => {
      const row = document.createElement("div");
      row.className = "fact-row";
      const left = document.createElement("div");
      const val = document.createElement("strong");
      val.textContent = `[${f.category}] ${f.raw_value} `;
      if (f.status === "denied") val.textContent += "(DENIED) ";
      const src = document.createElement("span");
      src.className = "source-tag";
      src.textContent = `${f.source_type}: ${f.source_locator}`;
      left.append(val, src);

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "btn btn-ghost";
      rmBtn.textContent = "Remove";
      rmBtn.onclick = () => applyProfilePatch([{ op: "remove", fact_id: f.fact_id }]);
      row.append(left, rmBtn);
      list.appendChild(row);
    });

    const isConfirmed = summary.confirmed_revision === summary.revision;
    $("btn-confirm-profile").textContent = isConfirmed ? "✓ Profile Confirmed" : "1. Confirm Profile";
    $("btn-generate-cv").disabled = !isConfirmed || state.busy;
  }

  function renderResults(summary) {
    const base = summary.baseline_ats ? summary.baseline_ats.total_score : null;
    const fin = summary.final_ats ? summary.final_ats.total_score : null;
    if (fin !== null && base !== null) {
      $("final-ats-delta").textContent = `ATS: ${base} → ${fin} / 100`;
    } else if (fin !== null) {
      $("final-ats-delta").textContent = `ATS Score: ${fin} / 100`;
    } else {
      $("final-ats-delta").textContent = "ATS Score: Unavailable";
    }

    const weakBox = $("weak-fit-banner");
    if (summary.final_ats && summary.final_ats.fit_tier === "WEAK") {
      weakBox.textContent = (summary.final_ats.warnings || []).join(" ") || "Weak match against must-have requirements.";
      weakBox.classList.remove("hidden");
    } else {
      weakBox.classList.add("hidden");
    }

    const bd = summary.final_ats ? summary.final_ats.breakdown : null;
    const bdEl = $("ats-breakdown");
    bdEl.replaceChildren();
    if (bd) {
      const p = document.createElement("p");
      p.textContent = `Keywords: ${bd.keyword_coverage_70 ?? "N/A"}/70 · Structure: ${bd.structure_10}/10 · Length: ${bd.length_10}/10 · Formatting: ${bd.formatting_10}/10`;
      bdEl.appendChild(p);
    }

    const mk = $("matched-kw");
    const ms = $("missing-kw");
    mk.replaceChildren();
    ms.replaceChildren();
    (summary.final_ats?.matched_keywords || []).forEach((k) => {
      const c = document.createElement("span");
      c.className = "chip";
      c.textContent = k;
      mk.appendChild(c);
    });
    (summary.final_ats?.missing_keywords || []).forEach((k) => {
      const c = document.createElement("span");
      c.className = "chip miss";
      c.textContent = k;
      ms.appendChild(c);
    });

    const cl = $("changelog-list");
    cl.replaceChildren();
    const changes = summary.change_log || [];
    if (!changes.length) {
      const p = document.createElement("p");
      p.className = "muted small";
      p.textContent = summary.path === "A" ? "Built from scratch from confirmed interview facts." : "No structural changes logged.";
      cl.appendChild(p);
    } else {
      changes.forEach((ch) => {
        const row = document.createElement("div");
        row.className = "change-row";
        row.textContent = `[${ch.section}] ${ch.before} → ${ch.after} (${ch.reason})`;
        cl.appendChild(row);
      });
    }

    $("dl-pdf").href = `/api/v1/sessions/${summary.session_id}/files/pdf`;
    $("dl-docx").href = `/api/v1/sessions/${summary.session_id}/files/docx`;

    // Build readable text preview from verified profile + final facts
    const prof = summary.candidate_profile || {};
    const lines = [prof.full_name || "Candidate", prof.contact_line || "", "", "VERIFIED FACTS INCLUDED:"];
    (prof.facts || []).filter((f) => f.status === "confirmed").forEach((f) => {
      lines.push(`• [${f.category}] ${f.raw_value} (${f.source_locator})`);
    });
    $("cv-preview").textContent = lines.join("\n");
  }

  function renderScreen(summary) {
    state.summary = summary;
    renderActivity(summary);

    const hasSession = Boolean(summary);
    $("btn-delete-session").classList.toggle("hidden", !hasSession);
    $("screen-start").classList.toggle("hidden", hasSession);
    $("screen-gaps").classList.add("hidden");
    $("screen-interview").classList.add("hidden");
    $("screen-review").classList.add("hidden");
    $("screen-results").classList.add("hidden");

    if (!summary) return;
    if (summary.path === "B") renderGapAnalysis(summary);

    if (summary.status === "INTERVIEWING" && summary.pending_question) {
      $("screen-interview").classList.remove("hidden");
      const q = summary.pending_question;
      $("interview-progress").textContent = `Question ${q.question_number} of max ${q.max_questions}`;
      $("question-text").textContent = q.question_text;
      $("question-why").textContent = q.why_it_matters;
    } else if (summary.status === "PROFILE_REVIEW" || summary.status === "PROFILE_CONFIRMED") {
      $("screen-review").classList.remove("hidden");
      renderProfileReview(summary);
    } else if (summary.status === "READY") {
      $("screen-results").classList.remove("hidden");
      renderResults(summary);
    }
    loadVerdicts(summary.session_id);
  }

  async function applyProfilePatch(edits) {
    if (!state.summary) return;
    clearMessages();
    setBusy(true, "Updating profile...");
    try {
      const updated = await apiFetch(`/api/v1/sessions/${state.summary.session_id}/profile`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expected_revision: state.summary.revision, edits }),
      });
      renderScreen(updated);
    } catch (err) {
      showError(err.message);
    } finally {
      setBusy(false);
      clearMessages();
    }
  }

  $("pick-path-a").onclick = () => setMode("A");
  $("pick-path-b").onclick = () => setMode("B");

  $("start-form").onsubmit = async (e) => {
    e.preventDefault();
    clearMessages();
    const formData = new FormData();
    formData.append("jd_text", $("jd-input").value);
    formData.append("mode", state.mode);
    if (state.mode === "B") {
      const file = $("cv-file-input").files[0];
      if (!file) {
        showError("Please attach your PDF or DOCX CV for Path B.");
        return;
      }
      formData.append("cv_file", file);
    }
    setBusy(true, "Analyzing job description and starting session...");
    try {
      const summary = await apiFetch("/api/v1/sessions", { method: "POST", body: formData });
      state.sessionId = summary.session_id;
      localStorage.setItem(STORAGE_KEY, summary.session_id);
      renderScreen(summary);
    } catch (err) {
      showError(err.message);
    } finally {
      setBusy(false);
      $("status-banner").classList.add("hidden");
    }
  };

  async function sendAnswer(action) {
    if (!state.summary || !state.summary.pending_question) return;
    clearMessages();
    const payload = {
      turn_id: state.summary.pending_question.turn_id,
      revision: state.summary.revision,
      action,
      answer: action === "reply" ? $("answer-input").value : "",
    };
    setBusy(true, "Processing response...");
    try {
      const updated = await apiFetch(`/api/v1/sessions/${state.summary.session_id}/answers`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      $("answer-input").value = "";
      renderScreen(updated);
    } catch (err) {
      showError(err.message);
    } finally {
      setBusy(false);
      $("status-banner").classList.add("hidden");
    }
  }

  $("answer-form").onsubmit = (e) => { e.preventDefault(); sendAnswer("reply"); };
  $("btn-deny").onclick = () => sendAnswer("deny");
  $("btn-skip").onclick = () => sendAnswer("skip");
  $("btn-finish-chat").onclick = () => sendAnswer("finish");

  $("header-form").onsubmit = (e) => {
    e.preventDefault();
    applyProfilePatch([{
      op: "set_header",
      full_name: $("input-full-name").value,
      contact_line: $("input-contact-line").value,
    }]);
  };

  $("add-fact-form").onsubmit = (e) => {
    e.preventDefault();
    const val = $("new-fact-value").value.trim();
    if (!val) return;
    $("new-fact-value").value = "";
    applyProfilePatch([{ op: "add", category: $("new-fact-category").value, value: val }]);
  };

  $("btn-confirm-profile").onclick = async () => {
    if (!state.summary) return;
    clearMessages();
    setBusy(true, "Confirming profile...");
    try {
      const updated = await apiFetch(`/api/v1/sessions/${state.summary.session_id}/confirm`, {
        method: "POST",
      });
      renderScreen(updated);
    } catch (err) {
      showError(err.message);
    } finally {
      setBusy(false);
      $("status-banner").classList.add("hidden");
    }
  };

  $("btn-generate-cv").onclick = async () => {
    if (!state.summary) return;
    clearMessages();
    setBusy(true, "Writing, fact-checking, scoring, and exporting PDF & DOCX...");
    try {
      const idemKey = `gen-rev-${state.summary.revision}-${Date.now()}`;
      const updated = await apiFetch(`/api/v1/sessions/${state.summary.session_id}/generate`, {
        method: "POST",
        headers: { "Idempotency-Key": idemKey },
      });
      renderScreen(updated);
    } catch (err) {
      showError(err.message);
    } finally {
      setBusy(false);
      $("status-banner").classList.add("hidden");
    }
  };

  $("btn-back-review").onclick = () => {
    if (!state.summary) return;
    state.summary.status = "PROFILE_REVIEW";
    renderScreen(state.summary);
  };

  $("btn-delete-session").onclick = async () => {
    if (!state.summary) return;
    clearMessages();
    try {
      await apiFetch(`/api/v1/sessions/${state.summary.session_id}`, { method: "DELETE" });
      localStorage.removeItem(STORAGE_KEY);
      state.sessionId = null;
      renderScreen(null);
      showStatus("Session and all files permanently deleted.");
    } catch (err) {
      showError(err.message);
    }
  };

  // Restore active session on page reload
  if (state.sessionId) {
    apiFetch(`/api/v1/sessions/${state.sessionId}`)
      .then((summary) => renderScreen(summary))
      .catch(() => {
        localStorage.removeItem(STORAGE_KEY);
        state.sessionId = null;
      });
  }
})();
