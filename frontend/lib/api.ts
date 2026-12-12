export const API_BASE = process.env.NEXT_PUBLIC_API_BASE || 'http://localhost:8000';

export type Decision = { decision: string; evidence: string };
export type ActionItem = {
  task: string;
  assignee: string | null;
  deadline: string | null;
  status: 'Open' | 'Completed' | string;
  evidence: string;
};
export type Entity = { text: string; label: string };
export type Topic = { topic: string; mentions: number; keywords: string[] };
export type Sentiment = {
  label: string;
  positive_cues: number;
  negative_cues: number;
  breakdown?: { positive: number; negative: number; neutral: number };
  note: string;
};
export type Analysis = {
  summary: string[];
  key_points: string[];
  decisions: Decision[];
  action_items: ActionItem[];
  entities: Entity[];
  topics: Topic[];
  sentiment: Sentiment;
  meta: { method: string; notice: string };
};

export type MeetingRecord = {
  id: string;
  title: string;
  created_at: string;
  transcript: string;
  analysis: Analysis;
};

export type MeetingSummaryItem = {
  id: string;
  title: string;
  created_at: string;
  word_count: number;
  action_item_count: number;
  open_action_items: number;
  decision_count: number;
  sentiment_label: string;
};

export type DashboardStats = {
  total_meetings: number;
  total_action_items: number;
  open_action_items: number;
  completed_action_items: number;
  total_decisions: number;
};

async function parseError(response: Response, fallback: string): Promise<string> {
  const body = await response.json().catch(() => ({}));
  return typeof body?.detail === 'string' ? body.detail : fallback;
}

async function request<T>(path: string, init?: RequestInit, fallbackError = 'Request failed'): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new Error(`Failed to fetch — could not reach the FastAPI server at ${API_BASE}.`);
  }
  if (!response.ok) {
    throw new Error(await parseError(response, fallbackError));
  }
  return response.json() as Promise<T>;
}

export async function checkHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/api/health`, { cache: 'no-store' });
    return res.ok;
  } catch {
    return false;
  }
}

export function analyzeTranscript(transcript: string, title: string): Promise<MeetingRecord> {
  return request<MeetingRecord>(
    '/api/meetings/analyze',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ transcript, title }),
    },
    'Could not analyze transcript.'
  );
}

export function uploadTranscript(file: File, title?: string): Promise<MeetingRecord> {
  const form = new FormData();
  form.append('file', file);
  if (title && title.trim()) {
    form.append('title', title.trim());
  }
  return request<MeetingRecord>(
    '/api/meetings/upload',
    { method: 'POST', body: form },
    'Could not upload transcript.'
  );
}

export function fetchMeetings(): Promise<MeetingSummaryItem[]> {
  return request<MeetingSummaryItem[]>('/api/meetings', { cache: 'no-store' }, 'Could not load meeting history.');
}

export function fetchMeeting(meetingId: string): Promise<MeetingRecord> {
  return request<MeetingRecord>(`/api/meetings/${encodeURIComponent(meetingId)}`, { cache: 'no-store' }, 'Could not load meeting details.');
}

export function deleteMeeting(meetingId: string): Promise<{ status: string; id: string }> {
  return request<{ status: string; id: string }>(
    `/api/meetings/${encodeURIComponent(meetingId)}`,
    { method: 'DELETE' },
    'Could not delete meeting.'
  );
}

export function updateActionItemStatus(
  meetingId: string,
  itemIndex: number,
  status: 'Open' | 'Completed'
): Promise<MeetingRecord> {
  return request<MeetingRecord>(
    `/api/meetings/${encodeURIComponent(meetingId)}/action-items/${itemIndex}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status }),
    },
    'Could not update action item.'
  );
}

export function fetchDashboardStats(): Promise<DashboardStats> {
  return request<DashboardStats>('/api/dashboard/stats', { cache: 'no-store' }, 'Could not load dashboard stats.');
}

