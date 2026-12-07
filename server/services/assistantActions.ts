import type Anthropic from '@anthropic-ai/sdk';
import { z } from 'zod';
import type { Db, Queryable } from '../db';
import type { TenantContext } from '../lib/access';
import { uuid, encryptSecret } from '../lib/crypto';
import { ApiError, conflict, forbidden, notFound } from '../lib/http';
import type { Permission } from '../lib/permissions';
import { WEBHOOK_EVENTS } from '../api-spec';
import { audit } from './audit';
import { addNote, assignCase, openManualCase } from './cases';
import { getProtection, PRESETS, setProtection } from './protection';
import { merchantDecision } from './trust';
import { dispatchWebhooks, enqueueWebhook } from './webhooks';
import { issueApiKey } from './tenants';

/* Actions the dashboard assistant can PROPOSE. The model never performs them.

   1. The model calls propose_action. The server checks the input, that the
      person asking holds the permission, and that the target exists, then
      stores a proposal (30 minutes) and shows it as a card: what will happen,
      on what, and why.
   2. Only the same person can click Agree. The action then runs with the
      permissions that person has at that moment (re-checked), through the same
      services the dashboard buttons use, and is audited as
      "assistant.action" with the proposal id.
   3. Maker-checker is unchanged: releasing a held payment still needs
      sessions.review, and nothing here bypasses an approval step. */

export const PROPOSAL_MINUTES = 30;

const paymentRef = z.string().trim().regex(/^[0-9a-f-]{8,36}$/i, 'Use the payment id or its 8-character short id');
const caseNo = z.number().int().positive();

export const ActionInput = z.discriminatedUnion('action', [
  z.object({ action: z.literal('review_payment'), payment: paymentRef, decision: z.enum(['release', 'reject']), note: z.string().trim().max(300).optional(), reason: z.string().trim().max(400) }),
  z.object({ action: z.literal('open_case'), payment: paymentRef, note: z.string().trim().max(1000).optional(), assignee: z.string().trim().max(200).optional(), reason: z.string().trim().max(400) }),
  z.object({ action: z.literal('assign_case'), case: caseNo, assignee: z.string().trim().max(200), reason: z.string().trim().max(400) }),
  z.object({ action: z.literal('note_case'), case: caseNo, note: z.string().trim().min(1).max(2000), reason: z.string().trim().max(400) }),
  z.object({
    action: z.literal('list_from_payment'),
    payment: paymentRef,
    list: z.enum(['allow', 'block']),
    what: z.enum(['customer', 'email_domain', 'bin', 'card_country']),
    note: z.string().trim().max(200).optional(),
    reason: z.string().trim().max(400),
  }),
  z.object({
    action: z.literal('manage_list'),
    list: z.enum(['allow', 'block']),
    kind: z.enum(['customer', 'email_domain', 'bin', 'card_country']),
    value: z.string().trim().min(1).max(200),
    operation: z.enum(['add', 'remove']),
    note: z.string().trim().max(200).optional(),
    reason: z.string().trim().max(400),
  }),
  z.object({
    action: z.literal('set_protection'),
    preset: z.enum(['cautious', 'balanced', 'relaxed']).optional(),
    holdAboveCents: z.number().int().positive().max(1e12).nullable().optional(),
    reason: z.string().trim().max(400),
  }),
  z.object({ action: z.literal('send_test_webhook'), event: z.enum(WEBHOOK_EVENTS.map((e) => e.event) as [string, ...string[]]), reason: z.string().trim().max(400) }),
  z.object({
    action: z.literal('manage_webhook_endpoint'),
    operation: z.enum(['add', 'update', 'remove']),
    url: z.string().url().optional(),
    secret: z.string().trim().min(16).max(128).optional(),
    events: z.array(z.string()).optional(),
    reason: z.string().trim().max(400),
  }),
  z.object({
    action: z.literal('manage_notification_channel'),
    operation: z.enum(['add', 'update', 'remove']),
    kind: z.enum(['email', 'telegram']),
    target: z.string().trim().min(1).max(200),
    events: z.array(z.string()).optional(),
    enabled: z.boolean().optional(),
    reason: z.string().trim().max(400),
  }),
  z.object({
    action: z.literal('export_data'),
    type: z.enum(['payments', 'cases', 'customers', 'audit']),
    days: z.number().int().min(1).max(365).default(30),
    format: z.enum(['csv', 'json']).default('csv'),
    to: z.string().email().optional(),
    reason: z.string().trim().max(400),
  }),
  z.object({
    action: z.literal('manage_api_key'),
    operation: z.enum(['create', 'revoke']),
    label: z.string().trim().min(1).max(100).optional(),
    keyId: z.string().trim().optional(),
    reason: z.string().trim().max(400),
  }),
  z.object({
    action: z.literal('update_tenant_config'),
    pulseConfig: z.record(z.string(), z.unknown()).optional(),
    reason: z.string().trim().max(400),
  }),
  z.object({
    action: z.literal('send_email'),
    to: z.string().email(),
    subject: z.string().trim().min(1).max(200),
    body: z.string().trim().min(1).max(10000),
    ctaLabel: z.string().trim().max(60).optional(),
    ctaUrl: z.string().url().optional(),
    tone: z.enum(['info', 'ok', 'warn', 'danger']).default('info'),
    reason: z.string().trim().max(400),
  }),
  z.object({
    action: z.literal('send_report'),
    type: z.enum(['risk_summary', 'payment_health', 'fraud_analysis', 'customer_behaviour', 'model_performance']),
    days: z.number().int().min(1).max(90).default(30),
    to: z.string().email(),
    reason: z.string().trim().max(400),
  }),
]);
export type ActionInput = z.infer<typeof ActionInput>;

const NEEDS: Record<ActionInput['action'], Permission> = {
  review_payment: 'sessions.review',
  open_case: 'cases.work',
  assign_case: 'cases.work',
  note_case: 'cases.work',
  list_from_payment: 'lists.manage',
  manage_list: 'lists.manage',
  set_protection: 'protection.manage',
  send_test_webhook: 'webhooks.manage',
  manage_webhook_endpoint: 'webhooks.manage',
  manage_notification_channel: 'notifications.manage',
  export_data: 'data.export',
  manage_api_key: 'keys.manage',
  update_tenant_config: 'protection.manage',
  send_email: 'notifications.manage',
  send_report: 'notifications.manage',
};

export const proposeTool: Anthropic.Tool = {
  name: 'propose_action',
  description: `Propose ONE change for the person to approve. It does NOT run: the person sees a card with Agree / Cancel and the server runs it only after Agree, with their own permissions. Use it when the person asks you to do something, or when an action clearly follows from your analysis (offer it, never insist). After proposing, say in one sentence what the card will do and that it waits for their Agree. Never say it is done.
Actions:
- review_payment {payment, decision: release|reject, note?}: decide a HELD payment awaiting review (needs the approver role).
- open_case {payment, note?, assignee?: email or "me"}: open a fraud case for a payment, optionally assigned at once.
- assign_case {case: number, assignee: email or "me" or "nobody"}; note_case {case, note}.
- list_from_payment {payment, list: allow|block, what: customer|email_domain|bin|card_country, note?}: put that payment's customer / email domain / card BIN / card country on the allow or block list (you never see the value; the server takes it from the payment).
- manage_list {list: allow|block, kind: customer|email_domain|bin|card_country, value, operation: add|remove, note?}: directly add or remove a value on an allow/block list.
- set_protection {preset?: cautious|balanced|relaxed, holdAboveCents?: number|null}: change protection settings (simulate_protection first when useful).
- send_test_webhook {event}: send a sample webhook marked test to the shop's endpoint.
- manage_webhook_endpoint {operation: add|update|remove, url?, secret?, events?}: add/update/remove the merchant webhook endpoint.
- manage_notification_channel {operation: add|update|remove, kind: email|telegram, target, events?, enabled?}: manage email/Telegram notification channels.
- export_data {type: payments|cases|customers|audit, days?, format: csv|json?, to?}: export data (emailed if 'to' given, otherwise download link).
- manage_api_key {operation: create|revoke, label?, keyId?}: create or revoke an API key.
- update_tenant_config {pulseConfig?}: update the tenant's Pulse configuration (risk thresholds, etc.).
- send_email {to, subject, body, ctaLabel?, ctaUrl?, tone?}: send a custom email (markdown body, optional CTA button).
- send_report {type: risk_summary|payment_health|fraud_analysis|customer_behaviour|model_performance, days?, to}: generate a report and email it.
Always give "reason": one sentence, in the person's language, of why.`,
  input_schema: {
    type: 'object',
    properties: {
      action: { type: 'string', enum: Object.keys(NEEDS) },
      payment: { type: 'string', description: 'Payment id or 8-character short id' },
      decision: { type: 'string', enum: ['release', 'reject'] },
      case: { type: 'integer', description: 'Case number, e.g. 12' },
      assignee: { type: 'string', description: 'Member email, "me" or "nobody"' },
      note: { type: 'string' },
      list: { type: 'string', enum: ['allow', 'block'] },
      what: { type: 'string', enum: ['customer', 'email_domain', 'bin', 'card_country'] },
      kind: { type: 'string', enum: ['customer', 'email_domain', 'bin', 'card_country'] },
      value: { type: 'string', description: 'Value to add/remove (customer id, email domain, BIN, or country code)' },
      operation: { type: 'string', enum: ['add', 'remove', 'create', 'revoke', 'update'] },
      preset: { type: 'string', enum: ['cautious', 'balanced', 'relaxed'] },
      holdAboveCents: { type: ['integer', 'null'] },
      event: { type: 'string', enum: WEBHOOK_EVENTS.map((e) => e.event) },
      url: { type: 'string', description: 'Webhook endpoint URL (https)' },
      secret: { type: 'string', description: 'Webhook signing secret' },
      events: { type: 'array', items: { type: 'string' }, description: 'Event types to subscribe' },
      target: { type: 'string', description: 'Notification target (email address or Telegram chat_id)' },
      enabled: { type: 'boolean' },
      type: { type: 'string', enum: ['risk_summary', 'payment_health', 'fraud_analysis', 'customer_behaviour', 'model_performance', 'payments', 'cases', 'customers', 'audit'] },
      days: { type: 'integer', description: 'Window in days (default 30)' },
      format: { type: 'string', enum: ['csv', 'json'] },
      to: { type: 'string', description: 'Recipient email address' },
      subject: { type: 'string', description: 'Email subject' },
      body: { type: 'string', description: 'Email body in markdown format' },
      ctaLabel: { type: 'string', description: 'Optional call-to-action button label' },
      ctaUrl: { type: 'string', description: 'Optional call-to-action button URL (must be https)' },
      tone: { type: 'string', enum: ['info', 'ok', 'warn', 'danger'] },
      label: { type: 'string', description: 'API key label (for create)' },
      keyId: { type: 'string', description: 'API key ID (for revoke)' },
      pulseConfig: { type: 'object', description: 'Pulse configuration object' },
      reason: { type: 'string' },
    },
    required: ['action', 'reason'],
  },
};

export interface ProposalCard {
  id: string;
  kind: string;
  title: string;
  details: string[];
  reason: string;
  expiresAt: string;
}

type Scope = { id: string; livemode: boolean };

async function findPayment(q: Queryable, s: Scope, ref: string) {
  const [p] = await q.query<{ id: string; order_ref: string; amount_cents: number; currency: string; verdict: string | null; review_status: string | null; customer_ref: string | null; customer_email_domain: string | null; card_bin: string | null; card_country: string | null }>(
    `SELECT id, order_ref, amount_cents, currency, verdict, review_status, customer_ref, customer_email_domain, card_bin, card_country
     FROM tx_sessions WHERE tenant_id=$1 AND livemode=$2 AND id::text LIKE $3 ORDER BY created_at DESC LIMIT 1`,
    [s.id, s.livemode, `${ref.toLowerCase()}%`],
  );
  if (!p) throw new ApiError(404, 'not_found', 'No payment with this id in this business and mode.');
  return p;
}

async function findMember(q: Queryable, t: TenantContext, who: string, vi: boolean) {
  if (who.toLowerCase() === 'nobody') return { id: null as string | null, label: vi ? 'không ai' : 'nobody' };
  if (who.toLowerCase() === 'me') return { id: t.user.id as string | null, label: t.user.email };
  const rows = await q.query<{ id: string; email: string }>(
    `SELECT u.id, u.email FROM tenant_members m JOIN users u ON u.id=m.user_id WHERE m.tenant_id=$1 AND (lower(u.email)=lower($2) OR lower(split_part(u.email,'@',1))=lower($2)) LIMIT 3`,
    [t.tenant.id, who],
  );
  const u = rows.find((r) => r.email.toLowerCase() === who.toLowerCase()) ?? (rows.length === 1 ? rows[0] : undefined);
  if (!u) throw notFound(rows.length > 1 ? 'Several members match; give the full email.' : 'No member of this business matches that person.');
  return { id: u.id as string | null, label: u.email };
}

async function findCase(q: Queryable, s: Scope, n: number) {
  const [c] = await q.query<{ id: string; number: number; title: string; status: string }>(
    `SELECT id, number, title, status FROM cases WHERE tenant_id=$1 AND livemode=$2 AND number=$3`,
    [s.id, s.livemode, n],
  );
  if (!c) throw new ApiError(404, 'not_found', `No case #${n} in this business and mode.`);
  return c;
}

const money = (cents: number, cur: string, vi = false) => `${(cur === 'VND' ? cents : cents / 100).toLocaleString(vi ? 'vi-VN' : 'en-US')} ${cur === 'VND' && vi ? '₫' : cur}`;

/** Checks a proposal and stores it; returns the card the person sees. Nothing changes. */
export async function propose(q: Queryable, t: TenantContext, raw: unknown, locale: 'vi' | 'en'): Promise<ProposalCard> {
  const parsed = ActionInput.safeParse(raw);
  if (!parsed.success) throw new ApiError(400, 'invalid', parsed.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`).join('; '));
  const a = parsed.data;
  if (!t.permissions.has(NEEDS[a.action])) {
    throw forbidden(`This person's role does not include ${NEEDS[a.action]}, so they cannot approve "${a.action}". Tell them who can (owner or approver for reviews).`);
  }
  const vi = locale === 'vi';
  const s = { id: t.tenant.id, livemode: t.livemode };
  let params: Record<string, unknown> = {};
  let title = '';
  const details: string[] = [];

  switch (a.action) {
    case 'review_payment': {
      const p = await findPayment(q, s, a.payment);
      if (p.verdict !== 'HOLD' || p.review_status !== 'PENDING') throw conflict('This payment is not held awaiting review.');
      params = { sessionId: p.id, decision: a.decision, note: a.note ?? null };
      title = vi ? `${a.decision === 'release' ? 'Duyệt' : 'Từ chối'} giao dịch đang giữ ${p.order_ref}` : `${a.decision === 'release' ? 'Release' : 'Reject'} held payment ${p.order_ref}`;
      details.push(`${vi ? 'Số tiền' : 'Amount'}: ${money(p.amount_cents, p.currency, vi)}`, `${vi ? 'Mã' : 'Id'}: ${p.id.slice(0, 8)}`);
      details.push(a.decision === 'release' ? (vi ? 'Cửa hàng được báo để tiếp tục thanh toán.' : 'The shop is notified to continue the payment.') : vi ? 'Giao dịch bị hủy, không bị trừ tiền.' : 'The payment is cancelled; nothing is charged.');
      if (a.note) details.push(`${vi ? 'Ghi chú' : 'Note'}: ${a.note}`);
      break;
    }
    case 'open_case': {
      const p = await findPayment(q, s, a.payment);
      const who = a.assignee ? await findMember(q, t, a.assignee, vi) : null;
      params = { sessionId: p.id, note: a.note ?? null, assigneeId: who?.id ?? null };
      title = vi ? `Mở hồ sơ gian lận cho ${p.order_ref}` : `Open a fraud case for ${p.order_ref}`;
      details.push(`${vi ? 'Số tiền' : 'Amount'}: ${money(p.amount_cents, p.currency, vi)} · ${p.verdict ?? '—'}`);
      if (who?.id) details.push(`${vi ? 'Giao cho' : 'Assign to'}: ${who.label}`);
      if (a.note) details.push(`${vi ? 'Ghi chú' : 'Note'}: ${a.note}`);
      break;
    }
    case 'assign_case': {
      const c = await findCase(q, s, a.case);
      const { id: assigneeId, label } = await findMember(q, t, a.assignee, vi);
      params = { caseId: c.id, assigneeId };
      title = vi ? `Giao hồ sơ #${c.number} cho ${label}` : `Assign case #${c.number} to ${label}`;
      details.push(c.title);
      break;
    }
    case 'note_case': {
      const c = await findCase(q, s, a.case);
      params = { caseId: c.id, note: a.note };
      title = vi ? `Thêm ghi chú vào hồ sơ #${c.number}` : `Add a note to case #${c.number}`;
      details.push(c.title, `“${a.note.slice(0, 200)}”`);
      break;
    }
    case 'list_from_payment': {
      const p = await findPayment(q, s, a.payment);
      const value = { customer: p.customer_ref, email_domain: p.customer_email_domain, bin: p.card_bin, card_country: p.card_country }[a.what];
      if (!value) throw new ApiError(400, 'no_value', `That payment has no ${a.what} recorded.`);
      const [dup] = await q.query(`SELECT 1 FROM tenant_lists WHERE tenant_id=$1 AND livemode=$2 AND kind=$3 AND value=$4`, [s.id, s.livemode, a.what, value]);
      if (dup) throw conflict('This value is already on a list.');
      params = { list: a.list, kind: a.what, value, note: a.note ?? `AI assistant · ${p.order_ref}` };
      const whatVi = { customer: 'khách hàng', email_domain: 'tên miền email', bin: 'BIN thẻ', card_country: 'quốc gia thẻ' }[a.what];
      const masked = a.what === 'customer' ? `${value.slice(0, 3)}…` : value;
      title = vi
        ? `Thêm ${whatVi} của ${p.order_ref} vào danh sách ${a.list === 'block' ? 'chặn' : 'cho phép'}`
        : `Put the ${a.what.replace('_', ' ')} of ${p.order_ref} on the ${a.list} list`;
      details.push(`${vi ? 'Giá trị' : 'Value'}: ${masked}`);
      details.push(a.list === 'block' ? (vi ? 'Các giao dịch sau khớp giá trị này sẽ bị từ chối.' : 'Later payments matching it are denied.') : vi ? 'Các giao dịch sau khớp giá trị này được tin cậy hơn.' : 'Later payments matching it are trusted.');
      break;
    }
    case 'set_protection': {
      if (a.preset === undefined && a.holdAboveCents === undefined) throw new ApiError(400, 'invalid', 'Give a preset or holdAboveCents.');
      const cur = await getProtection(q, t.tenant);
      params = { ...(a.preset ? { preset: a.preset } : {}), ...(a.holdAboveCents !== undefined ? { holdAboveCents: a.holdAboveCents } : {}) };
      title = vi ? 'Đổi cài đặt bảo vệ' : 'Change protection settings';
      if (a.preset) details.push(`${vi ? 'Mức' : 'Preset'}: ${cur.preset} → ${a.preset} (${vi ? 'ngưỡng' : 'threshold'} ${PRESETS[a.preset].threshold})`);
      if (a.holdAboveCents !== undefined) details.push(`${vi ? 'Giữ đơn trên' : 'Hold above'}: ${cur.holdAboveCents ?? '—'} → ${a.holdAboveCents ?? (vi ? 'tắt' : 'off')}`);
      details.push(`${vi ? 'Chế độ' : 'Mode'}: ${t.livemode ? 'LIVE' : 'TEST'}`);
      break;
    }
    case 'manage_list': {
      const [dup] = await q.query(`SELECT 1 FROM tenant_lists WHERE tenant_id=$1 AND livemode=$2 AND kind=$3 AND value=$4`, [s.id, s.livemode, a.kind, a.value]);
      if (a.operation === 'add' && dup) throw conflict('This value is already on a list.');
      if (a.operation === 'remove' && !dup) throw notFound('This value is not on the list.');
      params = { list: a.list, kind: a.kind, value: a.value, operation: a.operation, note: a.note ?? `AI assistant` };
      const whatVi = { customer: 'khách hàng', email_domain: 'tên miền email', bin: 'BIN thẻ', card_country: 'quốc gia thẻ' }[a.kind];
      const actionVi = a.operation === 'add' ? (vi ? 'Thêm vào' : 'Add to') : (vi ? 'Xóa khỏi' : 'Remove from');
      const listVi = a.list === 'block' ? (vi ? 'danh sách chặn' : 'block list') : (vi ? 'danh sách cho phép' : 'allow list');
      title = vi ? `${actionVi} ${whatVi} trong ${listVi}` : `${actionVi} ${a.kind.replace('_', ' ')} in ${a.list} list`;
      details.push(`${vi ? 'Giá trị' : 'Value'}: ${a.value}`);
      details.push(`${vi ? 'Danh sách' : 'List'}: ${listVi}`);
      break;
    }
    case 'manage_webhook_endpoint': {
      params = { operation: a.operation, url: a.url ?? null, secret: a.secret ?? null, events: a.events ?? null };
      const opVi = { add: vi ? 'Thêm' : 'Add', update: vi ? 'Cập nhật' : 'Update', remove: vi ? 'Xóa' : 'Remove' }[a.operation];
      title = vi ? `${opVi} endpoint webhook` : `${opVi} webhook endpoint`;
      if (a.url) details.push(`${vi ? 'URL' : 'URL'}: ${a.url}`);
      if (a.events?.length) details.push(`${vi ? 'Sự kiện' : 'Events'}: ${a.events.join(', ')}`);
      if (a.operation === 'remove') details.push(vi ? 'Webhook sẽ bị vô hiệu hóa.' : 'Webhook will be disabled.');
      break;
    }
    case 'manage_notification_channel': {
      params = { operation: a.operation, kind: a.kind, target: a.target, events: a.events ?? null, enabled: a.enabled ?? null };
      const opVi = { add: vi ? 'Thêm' : 'Add', update: vi ? 'Cập nhật' : 'Update', remove: vi ? 'Xóa' : 'Remove' }[a.operation];
      const kindVi = a.kind === 'email' ? (vi ? 'email' : 'email') : (vi ? 'Telegram' : 'Telegram');
      title = vi ? `${opVi} kênh thông báo ${kindVi}` : `${opVi} ${kindVi} notification channel`;
      details.push(`${vi ? 'Đích' : 'Target'}: ${a.target}`);
      if (a.events?.length) details.push(`${vi ? 'Sự kiện' : 'Events'}: ${a.events.join(', ')}`);
      if (a.enabled !== undefined) details.push(`${vi ? 'Trạng thái' : 'Status'}: ${a.enabled ? (vi ? 'Bật' : 'On') : (vi ? 'Tắt' : 'Off')}`);
      break;
    }
    case 'export_data': {
      params = { type: a.type, days: a.days, format: a.format, to: a.to ?? null };
      const typeVi = { payments: vi ? 'Thanh toán' : 'Payments', cases: vi ? 'Hồ sơ' : 'Cases', customers: vi ? 'Khách hàng' : 'Customers', audit: vi ? 'Nhật ký' : 'Audit' }[a.type];
      title = vi ? `Xuất ${typeVi} (${a.days} ngày, ${a.format.toUpperCase()})` : `Export ${a.type} (${a.days} days, ${a.format.toUpperCase()})`;
      details.push(`${vi ? 'Loại' : 'Type'}: ${typeVi}`);
      details.push(`${vi ? 'Khoảng thời gian' : 'Window'}: ${a.days} ${vi ? 'ngày' : 'days'}`);
      details.push(`${vi ? 'Định dạng' : 'Format'}: ${a.format.toUpperCase()}`);
      if (a.to) details.push(`${vi ? 'Gửi tới' : 'Send to'}: ${a.to}`);
      else details.push(vi ? 'Tải về qua liên kết sau khi xong.' : 'Download link provided when ready.');
      break;
    }
    case 'manage_api_key': {
      params = { operation: a.operation, label: a.label ?? null, keyId: a.keyId ?? null };
      const opVi = a.operation === 'create' ? (vi ? 'Tạo' : 'Create') : (vi ? 'Thu hồi' : 'Revoke');
      title = vi ? `${opVi} khóa API` : `${opVi} API key`;
      if (a.operation === 'create') details.push(`${vi ? 'Nhãn' : 'Label'}: ${a.label ?? (vi ? 'tự động' : 'auto')}`);
      else details.push(`${vi ? 'Mã khóa' : 'Key ID'}: ${a.keyId}`);
      break;
    }
    case 'update_tenant_config': {
      params = { pulseConfig: a.pulseConfig ?? {} };
      title = vi ? 'Cập nhật cấu hình Pulse' : 'Update Pulse configuration';
      if (a.pulseConfig) details.push(`${vi ? 'Cấu hình' : 'Config'}: ${JSON.stringify(a.pulseConfig).slice(0, 200)}`);
      break;
    }
    case 'send_test_webhook': {
      params = { event: a.event };
      title = vi ? `Gửi webhook thử ${a.event}` : `Send a test ${a.event} webhook`;
      details.push(t.tenant.webhook_url ? `→ ${t.tenant.webhook_url}` : vi ? 'Chưa có URL webhook: sự kiện chỉ được lưu.' : 'No webhook URL yet: the event is only recorded.');
      break;
    }
    case 'send_email': {
      params = { to: a.to, subject: a.subject, body: a.body, ctaLabel: a.ctaLabel ?? null, ctaUrl: a.ctaUrl ?? null, tone: a.tone };
      title = vi ? `Gửi email tới ${a.to}` : `Send email to ${a.to}`;
      details.push(`${vi ? 'Chủ đề' : 'Subject'}: ${a.subject}`);
      details.push(`${vi ? 'Người nhận' : 'To'}: ${a.to}`);
      if (a.ctaLabel && a.ctaUrl) details.push(`${vi ? 'Nút' : 'CTA'}: ${a.ctaLabel} → ${a.ctaUrl}`);
      details.push(`${vi ? 'Giọng' : 'Tone'}: ${a.tone}`);
      break;
    }
    case 'send_report': {
      const typeVi = { risk_summary: 'Tổng quan rủi ro', payment_health: 'Sức khỏe thanh toán', fraud_analysis: 'Phân tích gian lận', customer_behaviour: 'Hành vi khách hàng', model_performance: 'Hiệu suất mô hình' }[a.type];
      params = { type: a.type, days: a.days, to: a.to };
      title = vi ? `Gửi báo cáo ${typeVi} tới ${a.to}` : `Send ${a.type.replace('_', ' ')} report to ${a.to}`;
      details.push(`${vi ? 'Loại' : 'Type'}: ${typeVi}`);
      details.push(`${vi ? 'Khoảng thời gian' : 'Window'}: ${a.days} ${vi ? 'ngày' : 'days'}`);
      details.push(`${vi ? 'Người nhận' : 'To'}: ${a.to}`);
      break;
    }
  }

  const id = uuid();
  const [row] = await q.query<{ expires_at: Date }>(
    `INSERT INTO ai_actions (id, tenant_id, livemode, user_id, area, kind, params, summary, expires_at)
     VALUES ($1,$2,$3,$4,'dash',$5,$6,$7, NOW() + make_interval(mins => $8)) RETURNING expires_at`,
    [id, t.tenant.id, t.livemode, t.user.id, a.action, JSON.stringify(params), title, PROPOSAL_MINUTES],
  );
  return { id, kind: a.action, title, details, reason: a.reason, expiresAt: new Date(row.expires_at).toISOString() };
}

/** Runs a proposal the person agreed to, with their current permissions. */
export async function confirmAction(db: Db, t: TenantContext, id: string) {
  const [row] = await db.query<{ kind: ActionInput['action']; params: Record<string, unknown>; summary: string }>(
    `UPDATE ai_actions SET status='RUNNING', decided_at=NOW()
     WHERE id=$1 AND user_id=$2 AND tenant_id=$3 AND livemode=$4 AND area='dash' AND status='PENDING' AND expires_at > NOW()
     RETURNING kind, params, summary`,
    [id, t.user.id, t.tenant.id, t.livemode],
  );
  if (!row) throw conflict('This proposal has expired, was already handled, or belongs to someone else.');
  const p = row.params;
  let result: Record<string, unknown> = {};
  let link: string | null = null;
  try {
    if (!t.permissions.has(NEEDS[row.kind])) throw forbidden(`Your role no longer includes ${NEEDS[row.kind]}.`);
    switch (row.kind) {
      case 'review_payment': {
        await db.tx((q) => merchantDecision(q, t.tenant, { sessionId: String(p.sessionId), decision: p.decision as 'release' | 'reject', note: (p.note as string | null) ?? undefined }, t.actor));
        void dispatchWebhooks(db);
        link = `/admin/sessions/${p.sessionId}`;
        break;
      }
      case 'open_case': {
        const c = await openManualCase(db, t, String(p.sessionId), (p.note as string | null) ?? null);
        if (p.assigneeId) await assignCase(db, t, c.id, String(p.assigneeId));
        const [n] = await db.query<{ number: number }>(`SELECT number FROM cases WHERE id=$1`, [c.id]);
        result = { caseId: c.id, number: n?.number ?? null, created: c.created };
        link = `/admin/cases/${c.id}`;
        break;
      }
      case 'assign_case':
        await assignCase(db, t, String(p.caseId), (p.assigneeId as string | null) ?? null);
        link = `/admin/cases/${p.caseId}`;
        break;
      case 'note_case':
        await addNote(db, t, String(p.caseId), String(p.note), []);
        link = `/admin/cases/${p.caseId}`;
        break;
      case 'list_from_payment': {
        const rows = await db.query(
          `INSERT INTO tenant_lists (id, tenant_id, livemode, list, kind, value, note, created_by) VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
           ON CONFLICT (tenant_id, livemode, kind, value) DO NOTHING RETURNING id`,
          [uuid(), t.tenant.id, t.livemode, p.list, p.kind, p.value, p.note, t.actor.label],
        );
        if (!rows.length) throw conflict('This value is already on a list.');
        await audit(db, t.actor, `settings.list_${p.list}_added`, { tenantId: t.tenant.id, target: `${p.kind}:${p.value}`, detail: { livemode: t.livemode, via: 'assistant' } });
        link = '/admin/settings';
        break;
      }
      case 'set_protection':
        await setProtection(db, t.tenant, p as never, t.actor);
        await audit(db, t.actor, 'settings.protection_updated', { tenantId: t.tenant.id, detail: { ...p, livemode: t.livemode, via: 'assistant' } });
        link = '/admin/settings';
        break;
      case 'manage_list': {
        if (p.operation === 'add') {
          const rows = await db.query(
            `INSERT INTO tenant_lists (id, tenant_id, livemode, list, kind, value, note, created_by) VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
             ON CONFLICT (tenant_id, livemode, kind, value) DO NOTHING RETURNING id`,
            [uuid(), t.tenant.id, t.livemode, p.list, p.kind, p.value, p.note, t.actor.label],
          );
          if (!rows.length) throw conflict('This value is already on a list.');
        } else {
          const rows = await db.query(
            `DELETE FROM tenant_lists WHERE tenant_id=$1 AND livemode=$2 AND kind=$3 AND value=$4 RETURNING id`,
            [t.tenant.id, t.livemode, p.kind, p.value],
          );
          if (!rows.length) throw notFound('This value is not on the list.');
        }
        await audit(db, t.actor, `settings.list_${p.list}_${p.operation}`, { tenantId: t.tenant.id, target: `${p.kind}:${p.value}`, detail: { livemode: t.livemode, via: 'assistant' } });
        link = '/admin/settings';
        break;
      }
      case 'manage_webhook_endpoint': {
        if (p.operation === 'remove') {
          await db.query(
            `UPDATE tenants SET webhook_url=NULL, webhook_secret_enc=NULL WHERE id=$1`,
            [t.tenant.id],
          );
          await audit(db, t.actor, 'settings.webhook_removed', { tenantId: t.tenant.id, detail: { livemode: t.livemode, via: 'assistant' } });
        } else {
          const secretStr = p.secret ? String(p.secret) : null;
          const secretEnc = secretStr ? await encryptSecret(secretStr) : null;
          await db.query(
            `UPDATE tenants SET webhook_url=$1, webhook_secret_enc=$2 WHERE id=$3`,
            [p.url ?? null, secretEnc, t.tenant.id],
          );
          await audit(db, t.actor, p.operation === 'add' ? 'settings.webhook_added' : 'settings.webhook_updated', { tenantId: t.tenant.id, detail: { url: p.url, events: p.events, livemode: t.livemode, via: 'assistant' } });
        }
        link = '/admin/developers';
        break;
      }
      case 'manage_notification_channel': {
        if (p.operation === 'remove') {
          await db.query(
            `DELETE FROM notification_channels WHERE tenant_id=$1 AND kind=$2 AND target=$3`,
            [t.tenant.id, p.kind, p.target],
          );
          await audit(db, t.actor, 'settings.notification_removed', { tenantId: t.tenant.id, target: `${p.kind}:${p.target}`, detail: { livemode: t.livemode, via: 'assistant' } });
        } else {
          const events = p.events ?? ['session.held'];
          await db.query(
            `INSERT INTO notification_channels (id, tenant_id, kind, target, events, enabled, created_by)
             VALUES ($1,$2,$3,$4,$5,$6,$7)
             ON CONFLICT (tenant_id, kind, target) DO UPDATE SET events=$5, enabled=$6`,
            [uuid(), t.tenant.id, p.kind, p.target, events, p.enabled ?? true, t.actor.label],
          );
          await audit(db, t.actor, p.operation === 'add' ? 'settings.notification_added' : 'settings.notification_updated', { tenantId: t.tenant.id, target: `${p.kind}:${p.target}`, detail: { events, enabled: p.enabled ?? true, livemode: t.livemode, via: 'assistant' } });
        }
        link = '/admin/settings?tab=notifications';
        break;
      }
      case 'export_data': {
        const { runTool } = await import('./assistant');
        const scope = { id: t.tenant.id, livemode: t.livemode };
        let exportType = '';
        const typeVal = String(p.type);
        const daysVal = Number(p.days);
        const formatVal = String(p.format);
        switch (typeVal) {
          case 'payments': exportType = 'export_payments'; break;
          case 'cases': exportType = 'export_cases'; break;
          case 'customers': exportType = 'export_customers'; break;
          case 'audit': exportType = 'export_audit'; break;
        }
        const exportResult = await runTool(db, scope, true, exportType, { days: daysVal, format: formatVal });
        result = { export: exportResult };
        if (p.to) {
          const { deliverMail } = await import('./mail');
          const { renderCustom } = await import('./mailTemplates');
          const { mailLinks } = await import('./mailTemplates');
          const links = mailLinks();
          const typeLabel = { payments: 'Payments', cases: 'Cases', customers: 'Customers', audit: 'Audit Log' }[typeVal] ?? typeVal;
          const rendered = renderCustom({
            locale: 'vi',
            tone: 'info',
            subject: `${typeLabel} Export (${daysVal} days, ${formatVal.toUpperCase()})`,
            heading: `${typeLabel} Export`,
            body: `Your requested ${typeLabel.toLowerCase()} export is ready. The file is attached or available at the link below.`,
            ctaLabel: 'Download',
            ctaUrl: (exportResult as { url?: string }).url ?? links.dash,
          }, {
            name: t.tenant.name,
            email: String(p.to),
            company: t.tenant.name,
            sender: t.actor.label,
          }, undefined, links);
          const sent = await deliverMail({ to: String(p.to), subject: rendered.subject, text: rendered.text, html: rendered.html });
          if (!sent.ok) throw new Error(`Email could not be sent (${sent.error === 'not_configured' ? 'email delivery is not set up on this server' : sent.error ?? 'delivery failed'}).`);
          result = { ...result, emailed: true, to: p.to };
        }
        link = '/admin/sessions';
        break;
      }
      case 'manage_api_key': {
        if (p.operation === 'create') {
          const key = await issueApiKey(db, t.actor, t.tenant.id, String(p.label ?? 'AI Assistant'), undefined, t.livemode);
          result = { keyId: key.id, prefix: key.prefix, key: key.key };
        } else {
          const rows = await db.query(
            `UPDATE api_keys SET revoked_at=NOW() WHERE id=$1 AND tenant_id=$2 AND revoked_at IS NULL RETURNING id`,
            [p.keyId, t.tenant.id],
          );
          if (!rows.length) throw notFound('API key not found or already revoked.');
          result = { revoked: true, keyId: p.keyId };
        }
        await audit(db, t.actor, p.operation === 'create' ? 'settings.key_created' : 'settings.key_revoked', { tenantId: t.tenant.id, target: String(p.keyId ?? ''), detail: { label: p.label, livemode: t.livemode, via: 'assistant' } });
        link = '/admin/developers';
        break;
      }
      case 'update_tenant_config': {
        await db.query(
          `UPDATE tenants SET pulse_config = COALESCE(pulse_config, '{}'::jsonb) || $1 WHERE id=$2`,
          [JSON.stringify(p.pulseConfig ?? {}), t.tenant.id],
        );
        await audit(db, t.actor, 'settings.pulse_config_updated', { tenantId: t.tenant.id, detail: { config: p.pulseConfig, livemode: t.livemode, via: 'assistant' } });
        link = '/admin/settings';
        break;
      }
      case 'send_test_webhook': {
        const sample = WEBHOOK_EVENTS.find((e) => e.event === p.event)!;
        result = { deliveryId: await enqueueWebhook(db, t.tenant, sample.event, { ...sample.data, test: true }) };
        await dispatchWebhooks(db);
        link = '/admin/developers';
        break;
      }
      case 'send_email': {
        const { deliverMail } = await import('./mail');
        const { renderCustom } = await import('./mailTemplates');
        const { mailLinks } = await import('./mailTemplates');
        const links = mailLinks();
        const rendered = renderCustom({
          locale: 'vi',
          tone: p.tone as 'info' | 'ok' | 'warn' | 'danger',
          subject: String(p.subject),
          heading: String(p.subject),
          body: String(p.body),
          ctaLabel: p.ctaLabel as string | null,
          ctaUrl: p.ctaUrl as string | null,
        }, {
          name: t.tenant.name,
          email: String(p.to),
          company: t.tenant.name,
          sender: t.actor.label,
        }, undefined, links);
        const sent = await deliverMail({ to: String(p.to), subject: rendered.subject, text: rendered.text, html: rendered.html });
        if (!sent.ok) throw new Error(`Email could not be sent (${sent.error === 'not_configured' ? 'email delivery is not set up on this server' : sent.error ?? 'delivery failed'}).`);
        result = { sent: true, to: p.to };
        link = '/admin/settings?tab=notifications';
        break;
      }
      case 'send_report': {
        const { runTool } = await import('./assistant');
        const scope = { id: t.tenant.id, livemode: t.livemode };
        const report = await runTool(db, scope, true, 'generate_report', { type: p.type, days: p.days, format: 'markdown' });
        if (report && typeof report === 'object' && 'markdown' in report) {
          const { deliverMail } = await import('./mail');
          const { renderCustom } = await import('./mailTemplates');
          const { mailLinks } = await import('./mailTemplates');
          const links = mailLinks();
          const typeLabel = { risk_summary: 'Risk Summary', payment_health: 'Payment Health', fraud_analysis: 'Fraud Analysis', customer_behaviour: 'Customer Behaviour', model_performance: 'Model Performance' }[p.type as string] ?? p.type;
          const rendered = renderCustom({
            locale: 'vi',
            tone: 'info',
            subject: p.subject ? String(p.subject) : `${typeLabel} Report`,
            heading: `${typeLabel} Report`,
            body: (report as { markdown: string }).markdown,
            ctaLabel: 'Open dashboard',
            ctaUrl: links.dash,
          }, {
            name: t.tenant.name,
            email: String(p.to),
            company: t.tenant.name,
            sender: t.actor.label,
          }, undefined, links);
          const sent = await deliverMail({ to: String(p.to), subject: rendered.subject, text: rendered.text, html: rendered.html });
          if (!sent.ok) throw new Error(`Email could not be sent (${sent.error === 'not_configured' ? 'email delivery is not set up on this server' : sent.error ?? 'delivery failed'}).`);
          result = { sent: true, to: p.to, type: p.type };
          link = '/admin/settings?tab=notifications';
        } else {
          throw new Error('Failed to generate report');
        }
        break;
      }
    }
    await db.query(`UPDATE ai_actions SET status='DONE', result=$2 WHERE id=$1`, [id, JSON.stringify({ ...result, link })]);
    await audit(db, t.actor, 'assistant.action', { tenantId: t.tenant.id, target: id, detail: { kind: row.kind, summary: row.summary, livemode: t.livemode } });
    return { ok: true, summary: row.summary, link, ...result };
  } catch (err) {
    const message = err instanceof Error ? err.message.slice(0, 300) : 'Failed';
    await db.query(`UPDATE ai_actions SET status='FAILED', result=$2 WHERE id=$1`, [id, JSON.stringify({ error: message })]);
    if (err instanceof ApiError) throw err;
    console.error('[noosguard] assistant action failed', id, err);
    throw new ApiError(500, 'action_failed', message, { ref: id.slice(0, 8), reportable: true });
  }
}

/** The person sends a failed proposal to the NoosGuard operators (ops alert: /ops, plus Telegram/email when set up). Once per proposal. */
export async function reportFailedAction(db: Db, t: TenantContext, id: string, note: string | null) {
  const [row] = await db.query<{ kind: string; summary: string; result: { error?: string } | null; decided_at: string | null }>(
    `SELECT kind, summary, result, decided_at FROM ai_actions WHERE id=$1 AND user_id=$2 AND tenant_id=$3 AND area='dash' AND status='FAILED'`,
    [id, t.user.id, t.tenant.id],
  );
  if (!row) throw notFound('No failed proposal with this id.');
  const [already] = await db.query(`SELECT 1 FROM ops_alerts WHERE source='assistant' AND target=$1 LIMIT 1`, [id]);
  if (already) return { ok: true, ref: id.slice(0, 8), already: true };
  const { raiseOpsAlert } = await import('./opsAlerts');
  const error = row.result?.error ?? 'unknown';
  await raiseOpsAlert(db, {
    source: 'assistant',
    target: id,
    state: 'info',
    detail: { text: `AI action failed · ${t.tenant.name} (${t.livemode ? 'live' : 'test'}) · ${row.kind} · ${error} · reported by ${t.actor.label}${note ? ` · “${note}”` : ''}`, tenantId: t.tenant.id, tenant: t.tenant.name, livemode: t.livemode, kind: row.kind, summary: row.summary, error, reporter: t.actor.label, note, failedAt: row.decided_at },
    text: `NoosGuard ops: AI assistant action failed (ref ${id.slice(0, 8)})\nBusiness: ${t.tenant.name} (${t.livemode ? 'live' : 'test'})\nAction: ${row.kind}: ${row.summary}\nError: ${error}\nReported by: ${t.actor.label}${note ? `\nNote: ${note}` : ''}`,
  });
  await audit(db, t.actor, 'assistant.action_reported', { tenantId: t.tenant.id, target: id, detail: { kind: row.kind } });
  return { ok: true, ref: id.slice(0, 8), already: false };
}

export async function cancelAction(db: Db, t: TenantContext, id: string) {
  const rows = await db.query(`UPDATE ai_actions SET status='CANCELLED', decided_at=NOW() WHERE id=$1 AND user_id=$2 AND tenant_id=$3 AND status='PENDING' RETURNING id`, [id, t.user.id, t.tenant.id]);
  if (!rows.length) throw conflict('This proposal was already handled.');
  return { ok: true };
}

/* ------------------------------------------------ staff (admin site) */

const StaffActionInput = z.discriminatedUnion('action', [
  z.object({ action: z.literal('set_platform_setting'), key: z.string(), value: z.unknown(), reason: z.string().trim().max(400) }),
  z.object({ action: z.literal('suspend_business'), business: z.string().trim().min(2).max(120), why: z.string().trim().min(3).max(300), reason: z.string().trim().max(400) }),
  z.object({ action: z.literal('reactivate_business'), business: z.string().trim().min(2).max(120), reason: z.string().trim().max(400) }),
  z.object({ action: z.literal('update_inquiry'), inquiry: z.string().trim().min(3).max(40), status: z.enum(['NEW', 'CONTACTED', 'CLOSED']), reason: z.string().trim().max(400) }),
]);

export const staffProposeTool: Anthropic.Tool = {
  name: 'propose_action',
  description: `Propose ONE platform change for the staff member to approve. It does NOT run: they see a card with Agree / Cancel; it runs only after Agree, only for platform admins, and is audited. Say in one sentence what the card will do; never claim it is done.
Actions:
- set_platform_setting {key, value}: one platform setting (keys as in system_health → settings, e.g. assistantPerUserDaily, signupsOpen, dashboardNotice).
- suspend_business {business: name or id, why}: suspend a business (state the evidence first; it affects a real merchant).
- reactivate_business {business}.
- update_inquiry {inquiry: reference like INQ-…, status: NEW|CONTACTED|CLOSED}.
Always give "reason": one sentence of why.`,
  input_schema: {
    type: 'object',
    properties: {
      action: { type: 'string', enum: ['set_platform_setting', 'suspend_business', 'reactivate_business', 'update_inquiry'] },
      key: { type: 'string' },
      value: { description: 'New value (boolean, number or text)' },
      business: { type: 'string' },
      why: { type: 'string', description: 'Suspension reason shown to the business' },
      inquiry: { type: 'string' },
      status: { type: 'string', enum: ['NEW', 'CONTACTED', 'CLOSED'] },
      reason: { type: 'string' },
    },
    required: ['action', 'reason'],
  },
};

type Staff = { id: string; email: string; role: string };

async function staffTenant(q: Queryable, ref: string) {
  const [t] = await q.query<{ id: string; name: string; suspended: boolean }>(
    /^[0-9a-f-]{36}$/i.test(ref)
      ? `SELECT id, name, (suspended_at IS NOT NULL) AS suspended FROM tenants WHERE id=$1`
      : `SELECT id, name, (suspended_at IS NOT NULL) AS suspended FROM tenants WHERE name ILIKE '%' || $1 || '%' OR slug ILIKE '%' || $1 || '%' ORDER BY created_at LIMIT 1`,
    [ref],
  );
  if (!t) throw notFound('No business matches that name or id.');
  return t;
}

export async function staffPropose(q: Queryable, u: Staff, raw: unknown, locale: 'vi' | 'en', settingsSchema: z.ZodObject<z.ZodRawShape>): Promise<ProposalCard> {
  if (u.role !== 'PLATFORM_ADMIN') throw forbidden('Only platform admins can approve changes. Recommend the page instead.');
  const parsed = StaffActionInput.safeParse(raw);
  if (!parsed.success) throw new ApiError(400, 'invalid', parsed.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`).join('; '));
  const a = parsed.data;
  const vi = locale === 'vi';
  let params: Record<string, unknown> = {};
  let title = '';
  const details: string[] = [];
  switch (a.action) {
    case 'set_platform_setting': {
      const check = settingsSchema.safeParse({ [a.key]: a.value });
      if (!check.success || !(a.key in settingsSchema.shape)) throw new ApiError(400, 'invalid', `Unknown setting or invalid value for ${a.key}.`);
      params = { [a.key]: (check.data as Record<string, unknown>)[a.key] };
      title = vi ? `Đổi cài đặt nền tảng ${a.key}` : `Change platform setting ${a.key}`;
      details.push(`${a.key} → ${JSON.stringify(params[a.key])}`);
      break;
    }
    case 'suspend_business': {
      const t = await staffTenant(q, a.business);
      if (t.suspended) throw conflict('That business is already suspended.');
      params = { tenantId: t.id, why: a.why };
      title = vi ? `Tạm ngưng doanh nghiệp ${t.name}` : `Suspend business ${t.name}`;
      details.push(`${vi ? 'Lý do gửi doanh nghiệp' : 'Reason shown to the business'}: ${a.why}`, vi ? 'Thành viên chỉ còn xem được dữ liệu cho tới khi kích hoạt lại.' : 'Members can only read until it is reactivated.');
      break;
    }
    case 'reactivate_business': {
      const t = await staffTenant(q, a.business);
      if (!t.suspended) throw conflict('That business is not suspended.');
      params = { tenantId: t.id };
      title = vi ? `Kích hoạt lại ${t.name}` : `Reactivate ${t.name}`;
      break;
    }
    case 'update_inquiry': {
      const [i] = await q.query<{ id: string; reference: string; company: string | null; status: string }>(`SELECT id, reference, company, status FROM inquiries WHERE reference=$1`, [a.inquiry]);
      if (!i) throw notFound('No inquiry with that reference.');
      params = { inquiryId: i.id, status: a.status };
      title = vi ? `Đặt liên hệ ${i.reference} thành ${a.status}` : `Mark inquiry ${i.reference} ${a.status}`;
      if (i.company) details.push(i.company);
      details.push(`${i.status} → ${a.status}`);
      break;
    }
  }
  const id = uuid();
  const [row] = await q.query<{ expires_at: Date }>(
    `INSERT INTO ai_actions (id, tenant_id, livemode, user_id, area, kind, params, summary, expires_at)
     VALUES ($1,NULL,FALSE,$2,'ops',$3,$4,$5, NOW() + make_interval(mins => $6)) RETURNING expires_at`,
    [id, u.id, a.action, JSON.stringify(params), title, PROPOSAL_MINUTES],
  );
  return { id, kind: a.action, title, details, reason: a.reason, expiresAt: new Date(row.expires_at).toISOString() };
}

export async function staffConfirm(db: Db, u: Staff, id: string, setSettings: (patch: Record<string, unknown>, by: string) => Promise<unknown>) {
  if (u.role !== 'PLATFORM_ADMIN') throw forbidden('Platform admins only.');
  const [row] = await db.query<{ kind: string; params: Record<string, unknown>; summary: string }>(
    `UPDATE ai_actions SET status='RUNNING', decided_at=NOW() WHERE id=$1 AND user_id=$2 AND area='ops' AND status='PENDING' AND expires_at > NOW() RETURNING kind, params, summary`,
    [id, u.id],
  );
  if (!row) throw conflict('This proposal has expired, was already handled, or belongs to someone else.');
  const p = row.params;
  const actor = { id: u.id, label: `${u.email} (PLATFORM_ADMIN)` };
  let link: string | null = null;
  try {
    if (row.kind === 'set_platform_setting') {
      const changed = await setSettings(p, actor.label);
      await audit(db, actor, 'platform.settings_changed', { detail: { ...(changed as object), via: 'assistant' } });
      link = '/ops/settings';
    } else if (row.kind === 'suspend_business') {
      const r = await db.query(`UPDATE tenants SET suspended_at=NOW(), suspended_reason=$2 WHERE id=$1 AND suspended_at IS NULL RETURNING id`, [p.tenantId, p.why]);
      if (!r.length) throw conflict('Already suspended.');
      await audit(db, actor, 'platform.account_suspended', { tenantId: String(p.tenantId), detail: { reason: p.why, via: 'assistant' } });
      link = `/ops/accounts/${p.tenantId}`;
    } else if (row.kind === 'reactivate_business') {
      const r = await db.query(`UPDATE tenants SET suspended_at=NULL, suspended_reason=NULL WHERE id=$1 AND suspended_at IS NOT NULL RETURNING id`, [p.tenantId]);
      if (!r.length) throw conflict('Not suspended.');
      await audit(db, actor, 'platform.account_reactivated', { tenantId: String(p.tenantId), detail: { via: 'assistant' } });
      link = `/ops/accounts/${p.tenantId}`;
    } else if (row.kind === 'update_inquiry') {
      const [r] = await db.query<{ reference: string }>(`UPDATE inquiries SET status=$2, handled_by=$3, handled_at=NOW() WHERE id=$1 RETURNING reference`, [p.inquiryId, p.status, u.id]);
      if (!r) throw notFound('No such inquiry.');
      await audit(db, actor, 'platform.inquiry_updated', { target: r.reference, detail: { status: p.status, via: 'assistant' } });
      link = '/ops/inquiries';
    }
    await db.query(`UPDATE ai_actions SET status='DONE', result=$2 WHERE id=$1`, [id, JSON.stringify({ link })]);
    await audit(db, actor, 'assistant.action', { target: id, detail: { kind: row.kind, summary: row.summary } });
    return { ok: true, summary: row.summary, link };
  } catch (err) {
    await db.query(`UPDATE ai_actions SET status='FAILED', result=$2 WHERE id=$1`, [id, JSON.stringify({ error: err instanceof Error ? err.message.slice(0, 300) : 'Failed' })]);
    throw err;
  }
}

export async function staffCancel(db: Db, u: Staff, id: string) {
  const rows = await db.query(`UPDATE ai_actions SET status='CANCELLED', decided_at=NOW() WHERE id=$1 AND user_id=$2 AND area='ops' AND status='PENDING' RETURNING id`, [id, u.id]);
  if (!rows.length) throw conflict('This proposal was already handled.');
  return { ok: true };
}
