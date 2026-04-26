const fileInput = document.getElementById("fileInput");
const fileList = document.getElementById("fileList");
const fileCount = document.getElementById("fileCount");
const dropArea = document.getElementById("dropArea");
const rankBtn = document.getElementById("rankBtn");
const clearBtn = document.getElementById("clearBtn");
const jobDescInput = document.getElementById("jobDesc");
const scheduleTimeInput = document.getElementById("scheduleTime");
const notifyEmailInput = document.getElementById("notifyEmail");
const emailNoteInput = document.getElementById("emailNote");
const connectorIdInput = document.getElementById("connectorId");
const intervalMinutesInput = document.getElementById("intervalMinutes");
const loading = document.getElementById("loading");
const jobStatus = document.getElementById("jobStatus");
const errorDiv = document.getElementById("error");
const resultsDiv = document.getElementById("results");
const totalJobs = document.getElementById("totalJobs");
const activeJobs = document.getElementById("activeJobs");
const completedJobs = document.getElementById("completedJobs");
const totalShortlisted = document.getElementById("totalShortlisted");
const autoResumeCount = document.getElementById("autoResumeCount");
const automationCount = document.getElementById("automationCount");
const impactTimeSaved = document.getElementById("impactTimeSaved");
const impactCostSaved = document.getElementById("impactCostSaved");
const impactThroughput = document.getElementById("impactThroughput");
const impactAvgMatch = document.getElementById("impactAvgMatch");
const llmRuntime = document.getElementById("llmRuntime");
const llmScoreAdjust = document.getElementById("llmScoreAdjust");
const jobHistory = document.getElementById("jobHistory");
const timelineJobLabel = document.getElementById("timelineJobLabel");
const decisionTimeline = document.getElementById("decisionTimeline");
const notifyBtn = document.getElementById("notifyBtn");
const notifyState = document.getElementById("notifyState");
const toastContainer = document.getElementById("toastContainer");

const POLL_INTERVAL_MS = 3000;
const DASHBOARD_REFRESH_MS = 12000;

let selectedFiles = [];
let activeJobId = null;
let pollTimer = null;
let dashboardTimer = null;
let pollInFlight = false;
let hasStatusSnapshot = false;
const notifiedJobStates = new Map();
const knownJobStates = new Map();
let timelineJobId = null;
const jobsById = new Map();

function getApiBaseUrl() {
    const staticDevPorts = new Set(["5500", "5501", "5173"]);

    if (window.location.protocol === "file:" || staticDevPorts.has(window.location.port)) {
        return "http://127.0.0.1:8000";
    }

    return window.location.origin;
}

function isDesktopNotificationSupported() {
    return typeof window !== "undefined" && "Notification" in window;
}

function updateNotificationStateLabel() {
    if (!isDesktopNotificationSupported()) {
        notifyState.textContent = "Desktop notifications are not supported in this browser";
        notifyBtn.disabled = true;
        notifyBtn.textContent = "Unavailable";
        return;
    }

    const permission = Notification.permission;

    if (permission === "granted") {
        notifyState.textContent = "Desktop notifications are on";
        notifyBtn.textContent = "Notifications Enabled";
        notifyBtn.disabled = true;
        return;
    }

    if (permission === "denied") {
        notifyState.textContent = "Desktop notifications are blocked in browser settings";
        notifyBtn.textContent = "Blocked";
        notifyBtn.disabled = true;
        return;
    }

    notifyState.textContent = "Notifications are off";
    notifyBtn.textContent = "Enable Notifications";
    notifyBtn.disabled = false;
}

function showToast(message, tone = "info", durationMs = 5000) {
    const toast = document.createElement("div");
    toast.className = `toast ${tone}`;
    toast.textContent = message;
    toastContainer.appendChild(toast);

    setTimeout(() => {
        toast.remove();
    }, durationMs);
}

async function requestDesktopNotifications() {
    if (!isDesktopNotificationSupported()) {
        showToast("Desktop notifications are not supported in this browser.", "error");
        return;
    }

    if (Notification.permission === "granted") {
        updateNotificationStateLabel();
        showToast("Desktop notifications are already enabled.", "success");
        return;
    }

    const permission = await Notification.requestPermission();
    updateNotificationStateLabel();

    if (permission === "granted") {
        showToast("Desktop notifications enabled.", "success");
        new Notification("AI Resume Ranker", {
            body: "You will be notified when jobs are completed.",
        });
        return;
    }

    showToast("Notification permission was not granted.", "error");
}

function notifyJobCompletion(job) {
    const status = job.status || "unknown";
    const prior = notifiedJobStates.get(job.job_id);

    if (!["completed", "failed"].includes(status) || prior === status) {
        return;
    }

    notifiedJobStates.set(job.job_id, status);

    const jobTag = job.job_id.slice(0, 8);
    const shortlistCount = Array.isArray(job.shortlist) ? job.shortlist.length : 0;
    const resultCount = Array.isArray(job.results) ? job.results.length : 0;
    const title = status === "completed" ? "Job Completed" : "Job Failed";
    const emailTail = job.email_status === "sent"
        ? " Email sent."
        : (job.email_status === "failed" ? " Email failed." : "");
    const body = status === "completed"
        ? `Job ${jobTag}: ${shortlistCount} shortlisted from ${resultCount} result(s).`
        : `Job ${jobTag}: ${job.error || "Execution failed."}`;

    showToast(`${body}${emailTail}`, status === "completed" ? "success" : "error", 7000);

    if (isDesktopNotificationSupported() && Notification.permission === "granted") {
        new Notification(`AI Resume Ranker - ${title}`, { body });
    }
}

function showError(message) {
    errorDiv.textContent = message;
}

function showJobStatus(message) {
    jobStatus.textContent = message;
}

function setRunning(isRunning, message = "Processing...") {
    rankBtn.disabled = isRunning;
    loading.hidden = !isRunning;

    if (isRunning) {
        loading.textContent = message;
    }
}

function stopPolling() {
    if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
    }

    pollInFlight = false;
}

function getSelectedMode() {
    return document.querySelector('input[name="mode"]:checked').value;
}

function formatScheduleTime(value) {
    if (!value) {
        return "";
    }

    return new Date(value).toLocaleString();
}

function formatCompactNumber(value, fractionDigits = 2) {
    const number = Number(value) || 0;
    return number.toLocaleString(undefined, {
        minimumFractionDigits: fractionDigits,
        maximumFractionDigits: fractionDigits,
    });
}

function setTimelineJob(job) {
    if (!job || !job.job_id) {
        timelineJobId = null;
        timelineJobLabel.textContent = "Select a job to inspect decision flow.";
        decisionTimeline.replaceChildren();
        return;
    }

    timelineJobId = job.job_id;
    timelineJobLabel.textContent = `Timeline for Job ${job.job_id.slice(0, 8)} (${job.status || "unknown"})`;
    renderAgentTimeline(job);
}

function normalizeTimelineEvents(job) {
    const decisionEvents = Array.isArray(job.agent_decisions)
        ? job.agent_decisions.map((event) => ({
            type: "decision",
            time: event.time,
            title: `${event.stage || "decision"}: ${event.decision || "No decision text"}`,
            detail: `${event.observation || ""} ${event.outcome || ""}`.trim(),
            action: event.action || "",
        }))
        : [];

    const traceEvents = Array.isArray(job.agent_trace)
        ? job.agent_trace.map((event) => ({
            type: "trace",
            time: event.time,
            title: `${event.step || "step"} (${event.status || "info"})`,
            detail: event.detail || "",
            action: "",
        }))
        : [];

    return [...decisionEvents, ...traceEvents].sort((a, b) => {
        const first = new Date(a.time || 0).getTime();
        const second = new Date(b.time || 0).getTime();
        return first - second;
    });
}

function renderAgentTimeline(job) {
    decisionTimeline.replaceChildren();
    const events = normalizeTimelineEvents(job);

    if (!events.length) {
        const empty = document.createElement("p");
        empty.className = "empty-state";
        empty.textContent = "No agent timeline events for this job yet.";
        decisionTimeline.appendChild(empty);
        return;
    }

    events.slice(-24).forEach((event) => {
        const item = document.createElement("article");
        item.className = `timeline-item ${event.type}`;

        const head = document.createElement("div");
        head.className = "timeline-head";

        const title = document.createElement("strong");
        title.className = "timeline-title";
        title.textContent = event.title;

        const time = document.createElement("span");
        time.className = "timeline-time";
        time.textContent = event.time ? new Date(event.time).toLocaleString() : "time unknown";

        head.append(title, time);
        item.appendChild(head);

        if (event.action) {
            const action = document.createElement("p");
            action.className = "timeline-action";
            action.textContent = `Action: ${event.action}`;
            item.appendChild(action);
        }

        if (event.detail) {
            const detail = document.createElement("p");
            detail.className = "timeline-detail";
            detail.textContent = event.detail;
            item.appendChild(detail);
        }

        decisionTimeline.appendChild(item);
    });
}

function getEmailPreferences() {
    const notifyEmail = notifyEmailInput.value.trim();
    const emailNote = emailNoteInput.value.trim();
    return {
        notifyEmail,
        emailNote,
    };
}

function getConnectorId() {
    const value = connectorIdInput.value.trim();
    return value || null;
}

function getAutomationIntervalMinutes() {
    const raw = intervalMinutesInput.value.trim();
    if (!raw) {
        return null;
    }

    const value = Number(raw);
    if (!Number.isFinite(value) || value <= 0) {
        return null;
    }

    return Math.floor(value);
}

function isValidEmail(email) {
    if (!email) {
        return true;
    }

    return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
}

function setSelectedFiles(files) {
    const incomingFiles = Array.from(files);
    selectedFiles = incomingFiles.filter((file) => file.name.toLowerCase().endsWith(".pdf"));

    if (incomingFiles.length !== selectedFiles.length) {
        showError("Only PDF resumes are allowed.");
    } else {
        showError("");
    }

    showFiles();
}

function showFiles() {
    fileList.replaceChildren();

    if (selectedFiles.length === 0) {
        fileCount.textContent = "";
        return;
    }

    fileCount.textContent = `${selectedFiles.length} PDF file(s) selected`;

    selectedFiles.forEach((file) => {
        const item = document.createElement("p");
        item.textContent = file.name;
        fileList.appendChild(item);
    });
}

dropArea.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropArea.classList.add("dragging");
});

dropArea.addEventListener("dragleave", () => {
    dropArea.classList.remove("dragging");
});

dropArea.addEventListener("drop", (event) => {
    event.preventDefault();
    dropArea.classList.remove("dragging");
    setSelectedFiles(event.dataTransfer.files);
});

fileInput.addEventListener("change", () => {
    setSelectedFiles(fileInput.files);
});

clearBtn.addEventListener("click", () => {
    stopPolling();
    activeJobId = null;
    timelineJobId = null;
    fileInput.value = "";
    notifyEmailInput.value = "";
    emailNoteInput.value = "";
    connectorIdInput.value = "";
    intervalMinutesInput.value = "";
    selectedFiles = [];
    fileList.replaceChildren();
    resultsDiv.replaceChildren();
    fileCount.textContent = "";
    showJobStatus("");
    showError("");
    setRunning(false);
    setTimelineJob(null);
});

rankBtn.addEventListener("click", (event) => {
    event.preventDefault();
    rankResumes();
});

notifyBtn.addEventListener("click", () => {
    requestDesktopNotifications().catch((error) => {
        console.error(error);
        showToast("Could not enable notifications.", "error");
    });
});

connectorIdInput.addEventListener("change", () => {
    refreshAgentInventory().catch((error) => {
        console.warn("Could not refresh connector inventory.", error);
    });
});

async function parseJsonResponse(response) {
    const text = await response.text();

    if (!text) {
        return {};
    }

    try {
        return JSON.parse(text);
    } catch {
        throw new Error("Backend returned an invalid response.");
    }
}

function buildUploadFormData(jobDescription, runAt, emailPreferences, connectorId = null) {
    const formData = new FormData();
    formData.append("job_description", jobDescription);

    if (runAt) {
        formData.append("run_at", runAt);
    }

    if (connectorId) {
        formData.append("connector_id", connectorId);
    }

    if (emailPreferences?.notifyEmail) {
        formData.append("notify_email", emailPreferences.notifyEmail);
    }

    if (emailPreferences?.emailNote) {
        formData.append("email_note", emailPreferences.emailNote);
    }

    selectedFiles.forEach((file) => {
        formData.append("files", file);
    });

    return formData;
}

async function rankInstantly(jobDescription, emailPreferences) {
    const response = await fetch(`${getApiBaseUrl()}/rank-upload`, {
        method: "POST",
        body: buildUploadFormData(jobDescription, null, emailPreferences),
    });
    const data = await parseJsonResponse(response);

    if (!response.ok) {
        throw new Error(data.detail || data.error || "Ranking failed.");
    }

    return {
        resumes: data.ranked_resumes || [],
        emailStatus: data.email_status || "not_requested",
        emailDetail: data.email_detail || "",
    };
}

async function createRankingJob(
    jobDescription,
    runAt = new Date().toISOString(),
    emailPreferences = null,
    connectorId = null,
) {
    const response = await fetch(`${getApiBaseUrl()}/create-job`, {
        method: "POST",
        body: buildUploadFormData(jobDescription, runAt, emailPreferences, connectorId),
    });
    const data = await parseJsonResponse(response);

    if (!response.ok) {
        throw new Error(data.detail || data.error || "Failed to create ranking job.");
    }

    if (!data.job_id) {
        throw new Error("Backend did not return a job id.");
    }

    return data.job_id;
}

async function scheduleAutoResumeJob(jobDescription, runAt, emailPreferences, connectorId = null) {
    const response = await fetch(`${getApiBaseUrl()}/schedule-job`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            job_description: jobDescription,
            run_at: runAt,
            connector_id: connectorId,
            notify_email: emailPreferences?.notifyEmail || null,
            email_note: emailPreferences?.emailNote || null,
        }),
    });
    const data = await parseJsonResponse(response);

    if (!response.ok) {
        throw new Error(data.detail || data.error || "Failed to schedule job.");
    }

    if (!data.job_id) {
        throw new Error("Backend did not return a job id.");
    }

    return data.job_id;
}

async function runAutoFetchAgent(jobDescription, emailPreferences, connectorId = null) {
    const response = await fetch(`${getApiBaseUrl()}/agent-run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            job_description: jobDescription,
            connector_id: connectorId,
            notify_email: emailPreferences?.notifyEmail || null,
            email_note: emailPreferences?.emailNote || null,
        }),
    });
    const data = await parseJsonResponse(response);

    if (!response.ok) {
        throw new Error(data.detail || data.error || "Failed to run auto-fetch agent.");
    }

    if (!data.job_id) {
        throw new Error("Backend did not return a job id.");
    }

    return data.job_id;
}

async function createAutomationRule(jobDescription, options) {
    const response = await fetch(`${getApiBaseUrl()}/agent-automation`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            job_description: jobDescription,
            connector_id: options.connectorId || null,
            run_at: options.runAt || null,
            interval_minutes: options.intervalMinutes || null,
            notify_email: options.notifyEmail || null,
            email_note: options.emailNote || null,
            name: options.name || null,
        }),
    });
    const data = await parseJsonResponse(response);

    if (!response.ok) {
        throw new Error(data.detail || data.error || "Failed to create automation rule.");
    }

    if (!data.automation_id) {
        throw new Error("Backend did not return an automation id.");
    }

    return data;
}

function startPolling(jobId) {
    stopPolling();
    activeJobId = jobId;
    pollJob(jobId);
    pollTimer = setInterval(() => pollJob(jobId), POLL_INTERVAL_MS);
}

async function pollJob(jobId) {
    if (pollInFlight || activeJobId !== jobId) {
        return;
    }

    pollInFlight = true;

    try {
        const response = await fetch(`${getApiBaseUrl()}/job/${encodeURIComponent(jobId)}`);
        const job = await parseJsonResponse(response);

        if (!response.ok) {
            throw new Error(job.detail || job.error || "Failed to fetch job status.");
        }

        if (activeJobId !== jobId) {
            return;
        }

        if (job.status === "scheduled") {
            setRunning(false);
            showJobStatus(`Job ${jobId} scheduled for ${new Date(job.run_at).toLocaleString()}.`);
            jobsById.set(job.job_id, job);
            setTimelineJob(job);
            return;
        }

        if (job.status === "running") {
            setRunning(true);
            showJobStatus(`Job ${jobId} is running.`);
            jobsById.set(job.job_id, job);
            setTimelineJob(job);
            return;
        }

        if (job.status === "completed") {
            stopPolling();
            activeJobId = null;
            displayResults(job.results || []);
            setRunning(false);
            showJobStatus(`Job ${jobId} completed.`);
            jobsById.set(job.job_id, job);
            setTimelineJob(job);
            notifyJobCompletion(job);
            refreshDashboard();
            return;
        }

        if (job.status === "failed") {
            jobsById.set(job.job_id, job);
            setTimelineJob(job);
            notifyJobCompletion(job);
            throw new Error(job.error || "Ranking job failed.");
        }

        showJobStatus(`Job ${jobId} status: ${job.status || "unknown"}.`);
    } catch (error) {
        console.error(error);
        stopPolling();
        activeJobId = null;
        setRunning(false);
        showError(error.message || "Backend error or server not running.");
    } finally {
        pollInFlight = false;
    }
}

async function rankResumes() {
    const jobDescription = jobDescInput.value.trim();
    const mode = getSelectedMode();
    const scheduleTime = scheduleTimeInput.value;
    const emailPreferences = getEmailPreferences();
    const connectorId = getConnectorId();
    const intervalRawValue = intervalMinutesInput.value.trim();
    const intervalMinutes = getAutomationIntervalMinutes();

    stopPolling();
    activeJobId = null;
    showError("");
    showJobStatus("");
    resultsDiv.replaceChildren();

    if (!jobDescription) {
        showError("Please enter a job description.");
        return;
    }

    if (!isValidEmail(emailPreferences.notifyEmail)) {
        showError("Please enter a valid notification email.");
        return;
    }

    if (intervalRawValue && !intervalMinutes) {
        showError("Please enter a valid positive number for interval minutes.");
        return;
    }

    if ((mode === "instant" || mode === "async") && selectedFiles.length === 0) {
        showError("Please upload at least one PDF resume.");
        return;
    }

    try {
        if (mode === "instant") {
            setRunning(true);
            showJobStatus("Running instant ranking.");
            const instantResult = await rankInstantly(jobDescription, emailPreferences);
            displayResults(instantResult.resumes);
            showJobStatus("Instant ranking completed.");
            if (instantResult.emailStatus === "sent") {
                showToast(instantResult.emailDetail || "Shortlist email sent.", "success");
            } else if (instantResult.emailStatus === "failed") {
                showToast(instantResult.emailDetail || "Could not send shortlist email.", "error");
            }
            setRunning(false);
            return;
        }

        if (mode === "async") {
            setRunning(true);
            showJobStatus("Creating async ranking job.");
            const jobId = await createRankingJob(
                jobDescription,
                new Date().toISOString(),
                emailPreferences,
                connectorId,
            );
            refreshDashboard();
            startPolling(jobId);
            return;
        }

        if (mode === "schedule") {
            if (!scheduleTime) {
                showError("Please select a schedule time.");
                return;
            }

            const runAt = new Date(scheduleTime).toISOString();
            const scheduledLabel = formatScheduleTime(scheduleTime);
            setRunning(true, "Scheduling...");

            const jobId = selectedFiles.length > 0
                ? await createRankingJob(jobDescription, runAt, emailPreferences, connectorId)
                : await scheduleAutoResumeJob(jobDescription, runAt, emailPreferences, connectorId);

            setRunning(false);
            showJobStatus(`Job ${jobId} scheduled for ${scheduledLabel}.`);
            refreshDashboard();
            startPolling(jobId);
            return;
        }

        if (mode === "agent") {
            const runAt = scheduleTime ? new Date(scheduleTime).toISOString() : null;
            const shouldCreateAutomation = Boolean(runAt || intervalMinutes);

            if (shouldCreateAutomation) {
                setRunning(true, "Creating automation...");
                const automation = await createAutomationRule(jobDescription, {
                    connectorId,
                    runAt,
                    intervalMinutes,
                    notifyEmail: emailPreferences.notifyEmail,
                    emailNote: emailPreferences.emailNote,
                    name: intervalMinutes ? "Recurring Resume Automation" : "Scheduled Resume Automation",
                });
                setRunning(false);
                const nextRun = automation.next_run_at
                    ? new Date(automation.next_run_at).toLocaleString()
                    : "scheduled";
                showJobStatus(`Automation ${automation.automation_id} created. Next run: ${nextRun}.`);
                showToast(`Automation ${automation.automation_id.slice(0, 8)} is active.`, "success");
                refreshDashboard();
                return;
            }

            setRunning(true);
            showJobStatus("Running auto-fetch recruiter agent.");
            const jobId = await runAutoFetchAgent(jobDescription, emailPreferences, connectorId);
            refreshDashboard();
            startPolling(jobId);
            return;
        }
    } catch (error) {
        console.error(error);
        stopPolling();
        activeJobId = null;
        setRunning(false);
        showError(error.message || "Error occurred.");
    }
}

async function refreshAgentInventory() {
    try {
        const connectorId = getConnectorId();
        const query = connectorId ? `?connector_id=${encodeURIComponent(connectorId)}` : "";
        const response = await fetch(`${getApiBaseUrl()}/agent/resumes${query}`);
        const data = await parseJsonResponse(response);

        if (response.ok) {
            autoResumeCount.textContent = String(data.count || 0);
        }
    } catch (error) {
        console.warn("Could not refresh auto resume inventory.", error);
    }
}

async function refreshJobHistory() {
    try {
        const response = await fetch(`${getApiBaseUrl()}/jobs`);
        const data = await parseJsonResponse(response);

        if (!response.ok) {
            throw new Error(data.detail || "Could not load jobs.");
        }

        renderJobHistory(data.jobs || []);
    } catch (error) {
        console.warn("Could not refresh job history.", error);
    }
}

async function refreshAutomations() {
    try {
        const response = await fetch(`${getApiBaseUrl()}/automations`);
        const data = await parseJsonResponse(response);

        if (response.ok) {
            const automations = Array.isArray(data.automations) ? data.automations : [];
            automationCount.textContent = String(automations.length);
        }
    } catch (error) {
        console.warn("Could not refresh automations.", error);
    }
}

async function refreshSystemHealth() {
    try {
        const response = await fetch(`${getApiBaseUrl()}/health`);
        const data = await parseJsonResponse(response);

        if (!response.ok) {
            throw new Error(data.detail || "Could not load health.");
        }

        const backend = String(data.llm_backend || "none").toUpperCase();
        const llmEnabled = Boolean(data.llm_enabled);
        llmRuntime.textContent = llmEnabled ? `${backend} (${data.llm_model || "model"})` : "OFF";

        const scoreEnabled = Boolean(data.llm_score_adjustment_enabled);
        const scoreMax = Number(data.llm_score_adjustment_max || 0);
        llmScoreAdjust.textContent = scoreEnabled ? `ON (+/-${scoreMax.toFixed(2)})` : "OFF";
    } catch (error) {
        console.warn("Could not refresh system health.", error);
    }
}

async function refreshImpactMetrics() {
    try {
        const response = await fetch(`${getApiBaseUrl()}/agent/impact`);
        const data = await parseJsonResponse(response);

        if (!response.ok) {
            throw new Error(data.detail || "Could not load impact metrics.");
        }

        const impact = data.impact || {};
        const outcomes = impact.outcomes || {};
        impactTimeSaved.textContent = `${formatCompactNumber(outcomes.estimated_time_saved_minutes || 0, 1)}m`;
        impactCostSaved.textContent = `$${formatCompactNumber(outcomes.estimated_cost_saved_usd || 0, 2)}`;
        impactThroughput.textContent = `${formatCompactNumber(outcomes.throughput_resumes_per_hour || 0, 1)}/hr`;
        impactAvgMatch.textContent = formatCompactNumber(outcomes.avg_match_score || 0, 4);
    } catch (error) {
        console.warn("Could not refresh impact metrics.", error);
    }
}

async function refreshDashboard() {
    if (document.hidden) {
        return;
    }

    await Promise.all([
        refreshAgentInventory(),
        refreshJobHistory(),
        refreshAutomations(),
        refreshSystemHealth(),
        refreshImpactMetrics(),
    ]);
}

function startDashboardRefreshLoop() {
    if (dashboardTimer) {
        clearInterval(dashboardTimer);
    }

    dashboardTimer = setInterval(() => {
        refreshDashboard().catch((error) => {
            console.warn("Dashboard refresh failed.", error);
        });
    }, DASHBOARD_REFRESH_MS);
}

function renderJobHistory(jobs) {
    jobHistory.replaceChildren();
    jobsById.clear();

    jobs.forEach((job) => {
        jobsById.set(job.job_id, job);
        const previousState = knownJobStates.get(job.job_id);
        knownJobStates.set(job.job_id, job.status || "unknown");

        if (!hasStatusSnapshot) {
            return;
        }

        if (previousState && previousState !== job.status) {
            notifyJobCompletion(job);
        }
    });

    hasStatusSnapshot = true;

    const active = jobs.filter((job) => ["scheduled", "running"].includes(job.status)).length;
    const completed = jobs.filter((job) => job.status === "completed").length;
    const shortlisted = jobs.reduce((sum, job) => sum + (Array.isArray(job.shortlist) ? job.shortlist.length : 0), 0);

    totalJobs.textContent = String(jobs.length);
    activeJobs.textContent = String(active);
    completedJobs.textContent = String(completed);
    totalShortlisted.textContent = String(shortlisted);

    if (!jobs.length) {
        const empty = document.createElement("p");
        empty.className = "empty-state";
        empty.textContent = "No jobs yet.";
        jobHistory.appendChild(empty);
        setTimelineJob(null);
        return;
    }

    if (!timelineJobId) {
        setTimelineJob(jobs[0]);
    } else if (jobsById.has(timelineJobId)) {
        setTimelineJob(jobsById.get(timelineJobId));
    }

    jobs.slice(0, 12).forEach((job) => {
        const item = document.createElement("div");
        item.className = "job-item";

        const header = document.createElement("div");
        header.className = "job-item-header";

        const title = document.createElement("strong");
        title.textContent = `Job ${job.job_id.slice(0, 8)}`;

        const viewButton = document.createElement("button");
        viewButton.className = "job-action";
        viewButton.type = "button";
        viewButton.textContent = "View";
        viewButton.addEventListener("click", () => {
            activeJobId = job.job_id;
            setTimelineJob(job);
            if (job.status === "completed") {
                displayResults(job.results || []);
                showJobStatus(`Job ${job.job_id} completed.`);
                return;
            }
            startPolling(job.job_id);
        });

        header.append(title, viewButton);

        const meta = document.createElement("div");
        meta.className = "job-meta";

        const status = document.createElement("span");
        status.className = "status-pill";
        status.textContent = job.status || "unknown";

        const details = document.createElement("p");
        const resultCount = Array.isArray(job.results) ? job.results.length : 0;
        const shortlistCount = Array.isArray(job.shortlist) ? job.shortlist.length : 0;
        const emailSummary = job.email_status ? ` | email: ${job.email_status}` : "";
        const runtime = Number(job.metrics?.runtime_seconds || 0);
        const runtimeLabel = runtime > 0 ? ` | ${runtime.toFixed(1)}s` : "";
        const timeSaved = Number(job.metrics?.estimated_time_saved_minutes || 0);
        const savedLabel = timeSaved > 0 ? ` | saved ${timeSaved.toFixed(1)}m` : "";
        details.textContent = (
            `${job.resume_source || "unknown"} | ${resultCount} result(s) | `
            + `${shortlistCount} shortlisted${emailSummary}${runtimeLabel}${savedLabel} | `
            + `${new Date(job.run_at).toLocaleString()}`
        );

        meta.append(status, details);
        item.append(header, meta);
        jobHistory.appendChild(item);
    });
}

function createField(label, value) {
    const paragraph = document.createElement("p");
    const strong = document.createElement("strong");
    strong.textContent = `${label}: `;
    paragraph.append(strong, value);
    return paragraph;
}

function displayResults(resumes) {
    resultsDiv.replaceChildren();

    if (!resumes.length) {
        const empty = document.createElement("p");
        empty.className = "empty-state";
        empty.textContent = "No readable resumes were found.";
        resultsDiv.appendChild(empty);
        return;
    }

    resumes.forEach((resume, index) => {
        const card = document.createElement("article");
        card.className = "card";

        if (index === 0) {
            card.classList.add("top");
        }

        if (resume.shortlisted) {
            const badge = document.createElement("span");
            badge.className = "shortlist-badge";
            badge.textContent = "Shortlisted";
            card.appendChild(badge);
        }

        const title = document.createElement("h3");
        title.textContent = resume.file || "Unnamed resume";

        const scoreBar = document.createElement("div");
        scoreBar.className = "score-bar";

        const scoreFill = document.createElement("div");
        scoreFill.className = "score-fill";

        const rawScore = Number(resume.final_score) || 0;
        const scorePercent = Math.min(100, Math.max(0, rawScore * 100));
        scoreFill.style.width = `${scorePercent}%`;

        scoreBar.appendChild(scoreFill);

        const matched = Array.isArray(resume.matched_skills) && resume.matched_skills.length
            ? resume.matched_skills.join(", ")
            : "None";
        const missing = Array.isArray(resume.missing_skills) && resume.missing_skills.length
            ? resume.missing_skills.join(", ")
            : "None";

        card.append(
            title,
            scoreBar,
            createField("Combined Score", rawScore.toFixed(4)),
            createField("Match Score", Number(resume.match_score || 0).toFixed(4)),
            createField("Interest Score", Number(resume.interest_score || 0).toFixed(4)),
            createField("Matched", matched),
            createField("Missing", missing),
        );

        if (typeof resume.llm_interest_adjustment === "number") {
            const signed = resume.llm_interest_adjustment >= 0
                ? `+${resume.llm_interest_adjustment.toFixed(4)}`
                : resume.llm_interest_adjustment.toFixed(4);
            card.appendChild(createField("LLM Adjust", signed));
        }

        if (resume.engagement?.simulated_response) {
            card.appendChild(createField("Engagement", resume.engagement.simulated_response));
        }

        if (resume.ai_insight?.interest_label) {
            card.appendChild(createField("AI Interest", String(resume.ai_insight.interest_label).toUpperCase()));
        }

        if (resume.ai_insight?.match_explanation) {
            card.appendChild(createField("AI Insight", resume.ai_insight.match_explanation));
        }

        if (resume.reason) {
            const reason = document.createElement("p");
            reason.className = "reason";
            reason.textContent = resume.reason;
            card.appendChild(reason);
        }

        resultsDiv.appendChild(card);
    });
}

updateNotificationStateLabel();
refreshDashboard();
startDashboardRefreshLoop();

document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
        refreshDashboard().catch((error) => {
            console.warn("Dashboard refresh failed after tab became visible.", error);
        });
    }
});
