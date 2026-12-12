'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  API_BASE,
  Analysis,
  DashboardStats,
  MeetingRecord,
  MeetingSummaryItem,
  analyzeTranscript,
  checkHealth,
  deleteMeeting,
  fetchDashboardStats,
  fetchMeeting,
  fetchMeetings,
  updateActionItemStatus,
  uploadTranscript,
} from '../lib/api';
import {
  ArrowUpRight,
  BrainCircuit,
  Check,
  CheckCircle2,
  CircleHelp,
  Clock3,
  Copy,
  Download,
  FileText,
  History,
  ListChecks,
  LoaderCircle,
  Menu,
  RefreshCw,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
  Zap,
} from 'lucide-react';

type NavSection = 'overview' | 'analyze' | 'actions' | 'history' | 'insights' | 'settings' | 'help';
type ResultTab = 'Summary' | 'Decisions' | 'Action items' | 'Entities' | 'Topics & sentiment';

const SAMPLE_TITLE = 'Weekly Product Planning';
const SAMPLE_TRANSCRIPT = `Sarah: Let's review our priorities for this week's release. We agreed to use Next.js for the dashboard and FastAPI for the NLP backend.
Priya will prepare the updated UI mockups by Thursday. Rahul needs to review the API contract tomorrow.
Michael: Agreed. We decided to keep the first release focused on TXT, PDF, and DOCX transcripts.
There is a small concern about processing long transcripts, so the engineering team should test chunking next week.
Sarah: Before we close, let's recap our decisions. The dashboard integration deadline is Friday, the updated UI mockups are due Thursday, database optimization will be completed within two days, and the notification module will be completed by Monday.
Thank you, everyone. Let's stay on track and have a productive week.`;

function formatDate(iso: string): string {
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return iso;
  }
}

function buildMarkdownReport(title: string, analysis: Analysis): string {
  const lines: string[] = [`# ${title}`, ''];
  lines.push('## Executive Summary');
  (analysis.summary.length ? analysis.summary : ['No summary generated.']).forEach((s) => lines.push(`- ${s}`));
  lines.push('', '## Key Discussion Points');
  (analysis.key_points.length ? analysis.key_points : ['None.']).forEach((k) => lines.push(`- ${k}`));
  lines.push('', '## Decisions');
  (analysis.decisions.length ? analysis.decisions : []).forEach((d) => lines.push(`- ${d.decision}`));
  if (!analysis.decisions.length) lines.push('- No explicit decisions detected.');
  lines.push('', '## Action Items');
  if (analysis.action_items.length) {
    analysis.action_items.forEach((a) => {
      const box = a.status === 'Completed' ? 'x' : ' ';
      lines.push(`- [${box}] ${a.task} (Owner: ${a.assignee || 'Not specified'} | Due: ${a.deadline || 'Not specified'})`);
    });
  } else {
    lines.push('- No action items detected.');
  }
  lines.push('', '## Sentiment & Topics');
  lines.push(`- Sentiment: ${analysis.sentiment.label} (+${analysis.sentiment.positive_cues} / -${analysis.sentiment.negative_cues})`);
  analysis.topics.forEach((t) => lines.push(`- Topic: ${t.topic} (${t.mentions} matches: ${t.keywords.join(', ')})`));
  return lines.join('\n');
}

export default function Home() {
  const [section, setSection] = useState<NavSection>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [transcript, setTranscript] = useState('');
  const [title, setTitle] = useState(SAMPLE_TITLE);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);

  const [currentMeeting, setCurrentMeeting] = useState<MeetingRecord | null>(null);
  const [activeTab, setActiveTab] = useState<ResultTab>('Summary');

  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [meetings, setMeetings] = useState<MeetingSummaryItem[]>([]);
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [historySearch, setHistorySearch] = useState('');
  const [historyLoading, setHistoryLoading] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const resultsRef = useRef<HTMLElement | null>(null);
  const analyzerRef = useRef<HTMLElement | null>(null);

  const refreshWorkspace = useCallback(async () => {
    const ok = await checkHealth();
    setBackendOnline(ok);
    if (!ok) return;
    try {
      const [list, summaryStats] = await Promise.all([fetchMeetings(), fetchDashboardStats()]);
      setMeetings(list);
      setStats(summaryStats);
    } catch {
      // Keep UI usable even if secondary refresh fails
    }
  }, []);

  useEffect(() => {
    void refreshWorkspace();
  }, [refreshWorkspace]);

  const analysis = currentMeeting?.analysis ?? null;

  const filteredMeetings = useMemo(() => {
    const q = historySearch.trim().toLowerCase();
    if (!q) return meetings;
    return meetings.filter((m) => m.title.toLowerCase().includes(q));
  }, [meetings, historySearch]);

  const wordCount = useMemo(
    () => transcript.trim().split(/\s+/).filter(Boolean).length,
    [transcript]
  );

  async function runAnalysis() {
    setError('');
    setLoading(true);
    try {
      const record = await analyzeTranscript(transcript, title);
      setCurrentMeeting(record);
      setBackendOnline(true);
      setActiveTab('Summary');
      await refreshWorkspace();
      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth' }), 60);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unexpected error');
      void checkHealth().then(setBackendOnline);
    } finally {
      setLoading(false);
    }
  }

  async function onFile(file?: File) {
    if (!file) return;
    setError('');
    setLoading(true);
    const derivedTitle = file.name.replace(/\.[^.]+$/, '');
    try {
      const record = await uploadTranscript(file, derivedTitle);
      setTitle(record.title);
      setTranscript(record.transcript);
      setCurrentMeeting(record);
      setBackendOnline(true);
      setActiveTab('Summary');
      await refreshWorkspace();
      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth' }), 60);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Upload failed');
      void checkHealth().then(setBackendOnline);
    } finally {
      setLoading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  }

  async function openSavedMeeting(meetingId: string, preferredTab?: ResultTab) {
    setError('');
    setHistoryLoading(true);
    try {
      const record = await fetchMeeting(meetingId);
      setCurrentMeeting(record);
      setTitle(record.title);
      setTranscript(record.transcript);
      if (preferredTab) setActiveTab(preferredTab);
      setSection('overview');
      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth' }), 60);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not open saved meeting');
    } finally {
      setHistoryLoading(false);
    }
  }

  async function handleDeleteMeeting(meetingId: string) {
    try {
      await deleteMeeting(meetingId);
      if (currentMeeting?.id === meetingId) {
        setCurrentMeeting(null);
      }
      await refreshWorkspace();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not delete meeting');
    }
  }

  async function handleToggleActionItem(index: number) {
    if (!currentMeeting) return;
    const item = currentMeeting.analysis.action_items[index];
    if (!item) return;
    const nextStatus = item.status === 'Completed' ? 'Open' : 'Completed';
    try {
      const updated = await updateActionItemStatus(currentMeeting.id, index, nextStatus);
      setCurrentMeeting(updated);
      await refreshWorkspace();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not update task status');
    }
  }

  function loadSample() {
    setError('');
    setTitle(SAMPLE_TITLE);
    setTranscript(SAMPLE_TRANSCRIPT);
  }

  async function copySummary() {
    if (!analysis) return;
    const text = buildMarkdownReport(currentMeeting?.title || title, analysis);
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setError('Could not copy to clipboard.');
    }
  }

  function downloadReport() {
    if (!analysis) return;
    const md = buildMarkdownReport(currentMeeting?.title || title, analysis);
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(currentMeeting?.title || title || 'meeting').replace(/[^a-z0-9-_]+/gi, '_')}_report.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function navigateTo(target: NavSection) {
    setSection(target);
    setMobileMenuOpen(false);
    if (target === 'analyze') {
      setTimeout(() => analyzerRef.current?.scrollIntoView({ behavior: 'smooth' }), 40);
    } else if (target === 'actions') {
      setActiveTab('Action items');
      if (currentMeeting) {
        setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth' }), 40);
      } else if (meetings.length > 0) {
        void openSavedMeeting(meetings[0].id, 'Action items');
      }
    } else if (target === 'insights') {
      setActiveTab('Topics & sentiment');
      if (currentMeeting) {
        setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth' }), 40);
      } else if (meetings.length > 0) {
        void openSavedMeeting(meetings[0].id, 'Topics & sentiment');
      }
    } else if (target === 'history') {
      void refreshWorkspace();
    }
  }

  const tabs: ResultTab[] = ['Summary', 'Decisions', 'Action items', 'Entities', 'Topics & sentiment'];
  const displayedMeetingsCount = stats ? stats.total_meetings : currentMeeting ? 1 : 0;
  const displayedActionsCount = analysis
    ? analysis.action_items.length
    : stats
      ? stats.total_action_items
      : 0;
  const displayedDecisionsCount = analysis
    ? analysis.decisions.length
    : stats
      ? stats.total_decisions
      : 0;
  const displayedOpenCount = analysis
    ? analysis.action_items.filter((a) => a.status !== 'Completed').length
    : stats
      ? stats.open_action_items
      : 0;

  const sectionLabel: Record<NavSection, string> = {
    overview: 'Overview',
    analyze: 'Analyze meeting',
    actions: 'Action items',
    history: 'Meeting history',
    insights: 'AI insights',
    settings: 'Settings',
    help: 'Help center',
  };

  return (
    <main className="shell">
      <aside className={`sidebar ${mobileMenuOpen ? 'sidebar-open' : ''}`}>
        <div className="sidebar-top-row">
          <div className="brand">
            <span className="brand-icon"><BrainCircuit size={21} /></span>
            <span>meetmind<span className="brand-dot">.</span></span>
          </div>
          <button
            type="button"
            className="mobile-close"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close navigation"
          >
            <X size={18} />
          </button>
        </div>

        <div className="workspace">
          <div className="workspace-avatar">M</div>
          <div>
            <strong>My workspace</strong>
            <small>Local NLP Workspace</small>
          </div>
          <span className="chevron">⌄</span>
        </div>

        <p className="nav-label">WORKSPACE</p>
        <nav>
          <button
            type="button"
            className={`nav-item ${section === 'overview' ? 'active' : ''}`}
            onClick={() => navigateTo('overview')}
          >
            <span>▦</span> Overview
          </button>
          <button
            type="button"
            className={`nav-item ${section === 'analyze' ? 'active' : ''}`}
            onClick={() => navigateTo('analyze')}
          >
            <span>✧</span> Analyze meeting
          </button>
          <button
            type="button"
            className={`nav-item ${section === 'actions' ? 'active' : ''}`}
            onClick={() => navigateTo('actions')}
          >
            <span>☑</span> Action items <span className="nav-count">{displayedOpenCount}</span>
          </button>
          <button
            type="button"
            className={`nav-item ${section === 'history' ? 'active' : ''}`}
            onClick={() => navigateTo('history')}
          >
            <span>◷</span> Meeting history <span className="nav-count">{meetings.length}</span>
          </button>
          <button
            type="button"
            className={`nav-item ${section === 'insights' ? 'active' : ''}`}
            onClick={() => navigateTo('insights')}
          >
            <span>⌁</span> AI insights
          </button>
        </nav>

        <p className="nav-label nav-bottom">PREFERENCES</p>
        <button
          type="button"
          className={`nav-item ${section === 'settings' ? 'active' : ''}`}
          onClick={() => navigateTo('settings')}
        >
          <span>⚙</span> Settings
        </button>

        <div className="sidebar-bottom">
          <button type="button" className="help help-btn" onClick={() => navigateTo('help')}>
            <CircleHelp size={16} />
            <span>Help center</span>
            <ArrowUpRight size={14} />
          </button>
          <div className="profile">
            <div className="profile-avatar">TP</div>
            <div>
              <strong>Tanisha Porwal</strong>
              <small>MeetMind MVP</small>
            </div>
            <span className="chevron">···</span>
          </div>
        </div>
      </aside>

      <section className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={18} />
            </button>
            <div className="breadcrumb">
              Workspace <span>/</span> <b>{sectionLabel[section]}</b>
            </div>
          </div>
          <div className="top-actions">
            <button
              type="button"
              onClick={() => void refreshWorkspace()}
              className={`status-btn ${backendOnline === false ? 'status-offline' : backendOnline ? 'status-online' : ''}`}
              title="Click to re-check FastAPI server status"
            >
              <i />
              {backendOnline === null
                ? 'Checking API…'
                : backendOnline
                  ? 'Backend connected'
                  : 'Backend offline (port 8000)'}
            </button>
            <button
              type="button"
              className="icon-button"
              onClick={() => void refreshWorkspace()}
              aria-label="Refresh workspace data"
              title="Refresh workspace"
            >
              <RefreshCw size={15} />
            </button>
            <button type="button" className="upgrade" onClick={() => navigateTo('help')}>
              Setup guide <ArrowUpRight size={14} />
            </button>
          </div>
        </header>

        <div className="content">
          {section === 'history' ? (
            <section className="results">
              <div className="section-heading">
                <div>
                  <div className="eyebrow"><History size={13} /> SAVED TRANSCRIPTS</div>
                  <h2>Meeting history</h2>
                  <p>Stored locally in SQLite via the FastAPI backend.</p>
                </div>
                <button type="button" className="secondary-btn" onClick={() => navigateTo('analyze')}>
                  + New analysis
                </button>
              </div>

              <div className="history-search">
                <Search size={14} />
                <input
                  value={historySearch}
                  onChange={(e) => setHistorySearch(e.target.value)}
                  placeholder="Search saved meetings by title…"
                />
              </div>

              {backendOnline === false && (
                <div className="error">
                  FastAPI backend is offline.
                  <small>Start Terminal 1 inside backend/: uvicorn app.main:app --reload --port 8000</small>
                </div>
              )}

              {historyLoading ? (
                <p className="empty">Loading saved meeting…</p>
              ) : filteredMeetings.length === 0 ? (
                <p className="empty">No saved meetings yet. Analyze a transcript to store it here.</p>
              ) : (
                <div className="history-list">
                  {filteredMeetings.map((m) => (
                    <div key={m.id} className="history-card">
                      <div className="history-main" onClick={() => void openSavedMeeting(m.id)}>
                        <b>{m.title}</b>
                        <small>
                          {formatDate(m.created_at)} · {m.word_count} words · {m.action_item_count} tasks ({m.open_action_items} open) · {m.decision_count} decisions · {m.sentiment_label}
                        </small>
                      </div>
                      <div className="history-actions">
                        <button type="button" className="secondary-btn" onClick={() => void openSavedMeeting(m.id)}>
                          Open
                        </button>
                        <button
                          type="button"
                          className="danger-btn"
                          onClick={() => void handleDeleteMeeting(m.id)}
                          aria-label={`Delete ${m.title}`}
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          ) : section === 'settings' ? (
            <section className="results">
              <div className="section-heading">
                <div>
                  <div className="eyebrow"><Settings size={13} /> CONFIGURATION</div>
                  <h2>Workspace settings</h2>
                  <p>Connection diagnostics for your local FastAPI + SQLite backend.</p>
                </div>
              </div>
              <div className="settings-grid">
                <div className="sentiment-card">
                  <span>API Base URL</span>
                  <b>{API_BASE}</b>
                  <small>Configured via NEXT_PUBLIC_API_BASE (defaults to http://localhost:8000).</small>
                </div>
                <div className="sentiment-card">
                  <span>Backend Connection</span>
                  <b>{backendOnline ? 'Connected (HTTP 200 /api/health)' : 'Offline'}</b>
                  <small>Saved meetings in SQLite: {meetings.length}</small>
                </div>
              </div>
              <button type="button" className="secondary-btn" onClick={() => void refreshWorkspace()}>
                <RefreshCw size={14} /> Re-test backend connection
              </button>
            </section>
          ) : section === 'help' ? (
            <section className="results">
              <div className="section-heading">
                <div>
                  <div className="eyebrow"><CircleHelp size={13} /> QUICK START</div>
                  <h2>Help & local setup</h2>
                  <p>MeetMind requires both the FastAPI backend and Next.js frontend running locally.</p>
                </div>
              </div>
              <div className="help-steps">
                <div className="sentiment-card">
                  <span>Terminal 1 — FastAPI Backend (port 8000)</span>
                  <code>cd backend ; .\.venv\Scripts\Activate.ps1 ; uvicorn app.main:app --reload --port 8000</code>
                  <small>Verify at {API_BASE}/docs or {API_BASE}/api/health</small>
                </div>
                <div className="sentiment-card">
                  <span>Terminal 2 — Next.js Frontend (port 3000)</span>
                  <code>cd frontend ; npm run dev</code>
                  <small>If you see &quot;Failed to fetch&quot;, Terminal 1 is not running or port 8000 is blocked.</small>
                </div>
              </div>
            </section>
          ) : (
            <>
              <div className="welcome">
                <div>
                  <div className="eyebrow"><Sparkles size={13} /> YOUR MEETING, MADE CLEAR</div>
                  <h1>Every meeting.<br /><em>One clear direction.</em></h1>
                  <p>Turn conversations into clarity. Your AI meeting partner captures what matters, so you can focus on what’s next.</p>
                </div>
                <div className="hero-art">
                  <div className="orb orb-a" />
                  <div className="orb orb-b" />
                  <div className="floating-card">
                    <div className="mini-icon"><Sparkles size={15} /></div>
                    <div>
                      <b>Meeting distilled</b>
                      <small>From talk to action</small>
                    </div>
                    <span className="pulse-dot" />
                  </div>
                  <div className="art-lines"><div /><div /><div /><div /></div>
                  <div className="art-chip">✦ AI INSIGHTS</div>
                </div>
              </div>

              <div className="stats">
                <div className="stat-card">
                  <div className="stat-icon violet"><FileText size={17} /></div>
                  <div>
                    <small>Meetings analyzed</small>
                    <strong>{displayedMeetingsCount}</strong>
                    <span>{stats ? 'Saved in workspace' : 'In this session'}</span>
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-icon blue"><ListChecks size={17} /></div>
                  <div>
                    <small>Action items found</small>
                    <strong>{displayedActionsCount}</strong>
                    <span>{displayedOpenCount} open</span>
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-icon green"><CheckCircle2 size={17} /></div>
                  <div>
                    <small>Decisions captured</small>
                    <strong>{displayedDecisionsCount}</strong>
                    <span>Key outcomes</span>
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-icon amber"><Clock3 size={17} /></div>
                  <div>
                    <small>Time saved</small>
                    <strong>{displayedMeetingsCount ? `~${displayedMeetingsCount * 12}` : '—'}</strong>
                    <span>Minutes estimated</span>
                  </div>
                </div>
              </div>

              <section id="analyzer" ref={analyzerRef} className="analyzer">
                <div className="section-heading">
                  <div>
                    <div className="eyebrow">✦ WORKSPACE TOOL</div>
                    <h2>Analyze a meeting</h2>
                    <p>Bring your transcript. Leave with a plan.</p>
                  </div>
                  <div className="secure"><ShieldCheck size={15} /> Private by design</div>
                </div>

                <div className="analyzer-grid">
                  <div className="input-panel">
                    <label className="field-label" htmlFor="meeting-title">Meeting name</label>
                    <input
                      id="meeting-title"
                      value={title}
                      onChange={(e) => setTitle(e.target.value)}
                      placeholder="e.g. Weekly product sync"
                    />

                    <label className="field-label transcript-label" htmlFor="transcript">Transcript</label>
                    <textarea
                      id="transcript"
                      value={transcript}
                      onChange={(e) => setTranscript(e.target.value)}
                      placeholder={'Paste your meeting transcript here…\n\nMeetMind will identify the main discussion, decisions, and next steps.'}
                    />

                    <div className="input-footer">
                      <span>{wordCount} words</span>
                      <div className="input-actions">
                        <button type="button" className="sample-link" onClick={loadSample}>
                          Load sample
                        </button>
                        <label className="upload-link">
                          <Upload size={15} /> Upload TXT / PDF / DOCX
                          <input
                            ref={fileInputRef}
                            type="file"
                            accept=".txt,.pdf,.docx"
                            onChange={(e) => void onFile(e.target.files?.[0])}
                            hidden
                          />
                        </label>
                      </div>
                    </div>

                    <button
                      type="button"
                      className="analyze-button"
                      onClick={() => void runAnalysis()}
                      disabled={loading || transcript.trim().length < 30}
                    >
                      {loading ? (
                        <>
                          <LoaderCircle size={17} className="spin" /> Analyzing transcript…
                        </>
                      ) : (
                        <>
                          <Sparkles size={16} /> Generate meeting insights <ArrowUpRight size={16} />
                        </>
                      )}
                    </button>

                    {error && (
                      <div className="error">
                        {error}
                        <small>Ensure the FastAPI server is running at {API_BASE} (run uvicorn app.main:app --reload --port 8000).</small>
                      </div>
                    )}

                    <div className="fineprint">
                      <ShieldCheck size={13} /> AI-generated insights can be imperfect. Review before sharing.
                    </div>
                  </div>

                  <div className="workflow-panel">
                    <div className="workflow-head">
                      <span className="workflow-icon"><Zap size={17} /></span>
                      <div>
                        <b>Your workflow, simplified</b>
                        <small>From transcript to next steps</small>
                      </div>
                    </div>

                    <div className="steps">
                      <div className="step">
                        <div className="step-number">01</div>
                        <div>
                          <b>Drop in your transcript</b>
                          <p>Paste text or upload a TXT, PDF, or DOCX file.</p>
                        </div>
                      </div>
                      <div className="step">
                        <div className="step-number">02</div>
                        <div>
                          <b>Let NLP find the signal</b>
                          <p>TextRank summary, decisions, topics, entities &amp; sentiment.</p>
                        </div>
                      </div>
                      <div className="step">
                        <div className="step-number">03</div>
                        <div>
                          <b>Move work forward</b>
                          <p>Track action items with explicit owners and due dates.</p>
                        </div>
                      </div>
                    </div>

                    <div className="workflow-note">
                      <Sparkles size={15} />
                      <span>
                        <b>Less busywork, more momentum.</b>
                        <br />
                        Keep your team aligned after every conversation.
                      </span>
                    </div>
                  </div>
                </div>
              </section>

              {analysis && (
                <section ref={resultsRef} className="results">
                  <div className="section-heading">
                    <div>
                      <div className="eyebrow">✦ ANALYSIS COMPLETE</div>
                      <h2>Meeting insights</h2>
                      <p>Generated from “{currentMeeting?.title || title}”</p>
                    </div>
                    <div className="result-toolbar">
                      <button type="button" className="secondary-btn" onClick={() => void copySummary()}>
                        {copied ? <Check size={13} /> : <Copy size={13} />}
                        {copied ? 'Copied' : 'Copy'}
                      </button>
                      <button type="button" className="secondary-btn" onClick={downloadReport}>
                        <Download size={13} /> Report
                      </button>
                      <span className="complete-badge"><CheckCircle2 size={14} /> Ready</span>
                    </div>
                  </div>

                  <div className="tabs">
                    {tabs.map((tab) => (
                      <button
                        type="button"
                        key={tab}
                        className={activeTab === tab ? 'tab active-tab' : 'tab'}
                        onClick={() => setActiveTab(tab)}
                      >
                        {tab}
                      </button>
                    ))}
                  </div>

                  <div className="result-content">
                    {activeTab === 'Summary' && (
                      <>
                        <h3>Executive summary</h3>
                        <ul>{analysis.summary.map((s, i) => <li key={i}>{s}</li>)}</ul>
                        <h3>Key discussion points</h3>
                        <ul>{analysis.key_points.map((s, i) => <li key={i}>{s}</li>)}</ul>
                      </>
                    )}

                    {activeTab === 'Decisions' && (
                      analysis.decisions.length ? (
                        analysis.decisions.map((d, i) => (
                          <div className="result-row" key={i}>
                            <span className="result-check">✓</span>
                            <div>
                              <b>{d.decision}</b>
                              <small>Evidence: {d.evidence}</small>
                            </div>
                          </div>
                        ))
                      ) : (
                        <p className="empty">No explicit decisions detected.</p>
                      )
                    )}

                    {activeTab === 'Action items' && (
                      analysis.action_items.length ? (
                        analysis.action_items.map((a, i) => {
                          const isDone = a.status === 'Completed';
                          return (
                            <div className="task-row" key={i}>
                              <button
                                type="button"
                                className={`task-toggle ${isDone ? 'task-done' : ''}`}
                                onClick={() => void handleToggleActionItem(i)}
                                aria-label={`Mark task ${i + 1} as ${isDone ? 'Open' : 'Completed'}`}
                              >
                                {isDone && <Check size={11} />}
                              </button>
                              <div className="task-main">
                                <b className={isDone ? 'strike' : ''}>{a.task}</b>
                                <small>
                                  Owner: {a.assignee || 'Not specified'} · Due: {a.deadline || 'Not specified'}
                                </small>
                              </div>
                              <button
                                type="button"
                                className={isDone ? 'done-tag' : 'open-tag'}
                                onClick={() => void handleToggleActionItem(i)}
                              >
                                {isDone ? 'Completed' : 'Open'}
                              </button>
                            </div>
                          );
                        })
                      ) : (
                        <p className="empty">No action items detected.</p>
                      )
                    )}

                    {activeTab === 'Entities' && (
                      <div className="entity-wrap">
                        {analysis.entities.map((e, i) => (
                          <span className="entity-pill" key={i}>
                            <small>{e.label}</small>
                            {e.text}
                          </span>
                        ))}
                        {!analysis.entities.length && <p className="empty">No entities detected.</p>}
                      </div>
                    )}

                    {activeTab === 'Topics & sentiment' && (
                      <>
                        <div className="sentiment-card">
                          <span>Overall sentiment estimate</span>
                          <b>{analysis.sentiment.label}</b>
                          <small>
                            {analysis.sentiment.note}
                            {analysis.sentiment.breakdown
                              ? ` (Segments: ${analysis.sentiment.breakdown.positive} positive · ${analysis.sentiment.breakdown.neutral} neutral · ${analysis.sentiment.breakdown.negative} negative)`
                              : ''}
                          </small>
                        </div>
                        {analysis.topics.map((t, i) => (
                          <div className="topic-row" key={i}>
                            <b>{t.topic}</b>
                            <span>{t.mentions} keyword matches</span>
                            <small>{t.keywords.join(' · ')}</small>
                          </div>
                        ))}
                      </>
                    )}

                    <p className="notice">{analysis.meta.method} — {analysis.meta.notice}</p>
                  </div>
                </section>
              )}
            </>
          )}

          <footer>
            © 2026 MeetMind <span>Built for better conversations <span className="brand-dot">✦</span></span>
          </footer>
        </div>
      </section>
    </main>
  );
}
